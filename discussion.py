"""
Expert discussion engine for the "Agent discussion demo" tab.

The discussion runs in three phases:

1. Ideas       — every expert commits to a position without seeing the others'.
2. Debate      — experts take turns challenging a named colleague's claim. Those
                 who were challenged answer, and may hold, adjust or concede.
3. Conclusion  — a neutral moderator decides on the strength of the arguments,
                 the experts vote on the proposal, and the moderator finalises it.

This module knows nothing about Gradio or LangChain. The caller supplies plain
``ask(system_prompt, user_prompt) -> str`` functions, which also makes the flow
testable without a model.
"""

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from workflow_helpers import ROLE_RELEVANCE

Ask = Callable[[str, str], str]

MODERATOR = "Moderator"
MIN_PANEL_SIZE = 3      # a debate needs more than two voices when they are available
MAX_PARALLEL_CALLS = 3  # keep modest: inference providers rate-limit bursts

PHASE_IDEAS = "ideas"
PHASE_DEBATE = "debate"
PHASE_CONCLUSION = "conclusion"

HOLD, ADJUST, CONCEDE = "HOLD", "ADJUST", "CONCEDE"
AGREE, RESERVATIONS, DISAGREE, UNCLEAR = "AGREE", "RESERVATIONS", "DISAGREE", "UNCLEAR"


# ============================================================
# Data
# ============================================================

@dataclass
class Participant:
    """One expert at the table."""
    key: str
    name: str
    persona: str
    initial_position: str = ""
    position: str = ""      # current position, updated as the debate moves it
    last_stance: str = HOLD


@dataclass
class Turn:
    """One utterance (or a phase heading / notice) in the discussion."""
    kind: str               # heading, notice, framing, idea, challenge, reply, proposal, vote, final
    phase: str
    speaker: str
    text: str
    to: str = ""


@dataclass
class Conclusion:
    """The moderator's decision, split into the parts shown to the user."""
    answer: str
    reasons: str = ""
    set_aside: str = ""
    open_disagreements: str = ""


@dataclass
class Vote:
    name: str
    choice: str
    reason: str = ""


# ============================================================
# Parsing
# ============================================================

def clean_reply(text: str) -> str:
    """Drop the <think> blocks that reasoning models put before their answer."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def _one_line(text: str) -> str:
    return " ".join(text.split())


def parse_sections(text: str, labels: Sequence[str]) -> Dict[str, str]:
    """Split a labelled reply into {label: content}.

    Tolerates the decoration models like to add, e.g. ``**POSITION:**`` or
    ``## Position:``. Labels that are missing are left out of the result.
    """
    # Longest first, so "POSITION NOW" is not read as "POSITION"
    names = "|".join(re.escape(label) for label in sorted(labels, key=len, reverse=True))
    pattern = re.compile(
        rf"^[ \t>#*_\-]*(?:\d+[.)][ \t]*)?[*_]*({names})[ \t]*[*_]*[ \t]*:[ \t]*(?:\*\*|__)?[ \t]*",
        re.IGNORECASE | re.MULTILINE,
    )
    matches = list(pattern.finditer(text))
    sections: Dict[str, str] = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        value = text[match.end():end].strip()
        if value.endswith("**") and value.count("**") % 2:
            value = value[:-2].rstrip()
        label = match.group(1).upper()
        if value and label not in sections:
            sections[label] = value
    return sections


def _first_keyword(text: str, keywords: Dict[str, str], default: str) -> str:
    """Return the value of the keyword that occurs first in *text*."""
    found = [
        (match.start(), value)
        for keyword, value in keywords.items()
        if (match := re.search(rf"\b{keyword}", text, re.IGNORECASE))
    ]
    return min(found)[1] if found else default


def parse_stance(text: str) -> str:
    return _first_keyword(
        text, {"HOLD": HOLD, "ADJUST": ADJUST, "CONCEDE": CONCEDE}, HOLD
    )


def parse_vote(text: str) -> str:
    # "Agree, with reservations" is a reservation, not a plain yes
    if re.search(r"\bAGREE\b.{0,12}\bRESERVATION", text, re.IGNORECASE):
        return RESERVATIONS
    return _first_keyword(
        text,
        {"AGREE": AGREE, "RESERVATION": RESERVATIONS, "DISAGREE": DISAGREE},
        UNCLEAR,
    )


def find_names(text: str, names: Sequence[str]) -> List[str]:
    """Return the names mentioned in *text*, in order of appearance."""
    found = []
    for name in names:
        match = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE)
        if match:
            found.append((match.start(), name))
    return [name for _, name in sorted(found)]


# ============================================================
# Choosing who is at the table
# ============================================================

def choose_panel(
    enabled: Sequence[str],
    relevant: Sequence[str],
    requested: Sequence[str] = (),
    must_include: Sequence[str] = (),
    max_size: int = 4,
    allow_personas: bool = False,
) -> List[str]:
    """Pick the experts for a debate.

    If the user enabled no more experts than fit, all of them take part.
    Otherwise the panel is filled from *must_include*, then *requested* (the
    Planner's picks), then *relevant* (keyword scoring). A panel that is still
    too small to debate is topped up with experts of a different type.
    """
    enabled = list(enabled)
    max_size = max(2, max_size)
    if len(enabled) <= max_size:
        return enabled

    def is_persona(key: str) -> bool:
        return bool(ROLE_RELEVANCE.get(key, {}).get("is_persona"))

    eligible = [k for k in enabled if allow_personas or not is_persona(k)]
    panel: List[str] = []
    for key in [*must_include, *requested, *relevant]:
        if key in eligible and key not in panel and len(panel) < max_size:
            panel.append(key)

    def role_type(key: str) -> str:
        return ROLE_RELEVANCE.get(key, {}).get("role_type", key)

    # The user's non-persona choices come first; personas only if too few are left
    for pool in (eligible, enabled):
        while len(panel) < min(MIN_PANEL_SIZE, max_size):
            rest = [k for k in pool if k not in panel]
            if not rest:
                break
            types = {role_type(k) for k in panel}
            panel.append(next((k for k in rest if role_type(k) not in types), rest[0]))
    return panel


# ============================================================
# Prompts
# ============================================================

_LANGUAGE_RULE = (
    "Write in the same language as the question, but keep the section labels "
    "exactly as given, in English capitals."
)

_EXPERT_RULES = (
    "\n\nYou are at a table with other experts, in a live discussion that must end in a decision. "
    "Speak in the first person, as yourself, in plain conversational sentences. "
    "Argue from your own expertise and values, and stay in character. "
    "Do not try to cover every side: the others will do that. "
    "Never invent sources, studies or statistics.\n" + _LANGUAGE_RULE
)

_IDEA_TASK = (
    "\n\nThis is the opening round. You have not heard the others yet. "
    "Commit to one clear position of your own. Do not hedge with 'it depends'.\n\n"
    "Respond in exactly this format:\n"
    "POSITION: <what you think should be done or concluded, in one sentence>\n"
    "ARGUMENT: <your best reasons and any concrete idea you propose, 2-4 sentences>\n"
    "WORRY: <what you expect the others to overlook, one sentence>"
)

_CHALLENGE_TASK = (
    "\n\nThis is the debate round, and it is your turn to challenge a colleague. "
    "Pick the ONE colleague whose view you most need to contest and go after a specific claim "
    "they made. Say why it is wrong, risky or incomplete: a faulty assumption, a cost, a "
    "counterexample or a consequence they ignored. Polite agreement adds nothing. "
    "If you agree with everyone's direction, attack the weakest assumption behind it. "
    "Do not repeat a challenge that has already been made.\n\n"
    "Respond in exactly this format:\n"
    "TO: <the colleague's name>\n"
    "CLAIM: <the claim you contest, in a few words>\n"
    "CHALLENGE: <speak directly to them, 2-4 sentences>\n"
    "INSTEAD: <what you would do instead, one sentence>"
)

_REPLY_TASK = (
    "\n\nColleagues have challenged you, and you now answer them. "
    "Deal with their actual argument rather than restating your view. "
    "If the argument is good, say so and change your position. If it is not, explain what is "
    "wrong with it. Do not give in just to be agreeable, and do not hold on out of pride.\n\n"
    "Respond in exactly this format:\n"
    "REPLY: <speak directly to the challengers by name, 2-4 sentences>\n"
    "STANCE: <HOLD, ADJUST or CONCEDE>\n"
    "POSITION NOW: <your position after this exchange, in one sentence>"
)

_VOTE_TASK = (
    "\n\nThe moderator has proposed a conclusion. Judge it by your own position as it stands now "
    "and by the arguments made. You are not expected to agree.\n\n"
    "Respond in exactly this format:\n"
    "VOTE: <AGREE, RESERVATIONS or DISAGREE>\n"
    "REASON: <one or two sentences. If you do not fully agree, say what must change>"
)

_MODERATOR_RULES = (
    "You are the neutral moderator of an expert discussion. You have no view of your own to "
    "defend.\n" + _LANGUAGE_RULE
)

_FRAMING_TASK = (
    "\n\nOpen the discussion. Say what has to be decided and where reasonable experts are likely "
    "to disagree. Do NOT answer the question or hint at an answer. "
    "Then choose the experts whose perspectives are relevant and most likely to clash.\n\n"
    "Respond in exactly this format:\n"
    "QUESTION: <what has to be decided, one sentence>\n"
    "TENSIONS: <the two or three real trade-offs to debate, 1-3 sentences>\n"
    "EXPERTS: <names from the list, separated by commas>"
)

_CONCLUSION_TASK = (
    "\n\nThe debate is over and you must bring it to a conclusion.\n"
    "- Decide on the strength of the arguments. Do not count heads, and do not blend every view "
    "into a vague compromise.\n"
    "- Build on what was said in the debate, including positions that changed.\n"
    "- Never claim agreement that was not expressed.\n"
    "- Never invent sources, studies or statistics.\n\n"
    "Respond in exactly this format:\n"
    "CONCLUSION: <the direct answer to the user's question, in the required output format, with no "
    "mention of the experts or the debate>\n"
    "DECISIVE ARGUMENTS: <the arguments that settled it and who made them, 2-4 sentences>\n"
    "SET ASIDE: <the strongest view that lost and why it lost, 1-2 sentences>\n"
    "STILL DISPUTED: <what the experts still disagree on, or 'Nothing significant'>"
)

_CONCLUSION_LABELS = ("CONCLUSION", "DECISIVE ARGUMENTS", "SET ASIDE", "STILL DISPUTED")


def _parse_conclusion(text: str) -> Conclusion:
    parts = parse_sections(text, _CONCLUSION_LABELS)
    return Conclusion(
        answer=parts.get("CONCLUSION", text),
        reasons=parts.get("DECISIVE ARGUMENTS", ""),
        set_aside=parts.get("SET ASIDE", ""),
        open_disagreements=parts.get("STILL DISPUTED", ""),
    )


# ============================================================
# The discussion
# ============================================================

@dataclass
class Discussion:
    """Runs a discussion and keeps its state.

    ``run()`` yields each Turn as soon as it exists, so a UI can show the
    discussion live. The outcome is in ``conclusion`` and ``votes`` afterwards.
    """
    question: str
    participants: List[Participant]
    ask_expert: Ask
    ask_moderator: Ask
    rounds: int = 2
    framing: str = ""
    evidence: str = ""
    format_instruction: str = ""
    # Checks a finished answer; returns what to correct, or "" when it is fine
    review: Optional[Callable[[str], str]] = None

    turns: List[Turn] = field(default_factory=list)
    votes: List[Vote] = field(default_factory=list)
    conclusion: Optional[Conclusion] = None

    # --- Context given to the models ---

    def _brief(self) -> str:
        parts = [f"QUESTION FROM THE USER:\n{self.question}"]
        if self.framing:
            parts.append(f"MODERATOR'S OPENING:\n{self.framing}")
        if self.evidence:
            parts.append(self.evidence)
        return "\n\n".join(parts)

    def transcript(self) -> str:
        lines = []
        for turn in self.turns:
            if turn.kind in ("idea", "challenge", "reply"):
                who = f"{turn.speaker} (to {turn.to})" if turn.to else turn.speaker
                lines.append(f"[{who}]\n{turn.text}")
        return "DISCUSSION SO FAR:\n\n" + "\n\n".join(lines)

    def _positions(self) -> str:
        return "WHERE EVERYONE STANDS NOW:\n" + "\n".join(
            f"- {p.name}: {p.position}" for p in self.participants
        )

    # --- Model calls ---

    @staticmethod
    def _call(ask: Ask, system: str, user: str) -> str:
        """Ask once more if the model returns nothing, then give up."""
        for _ in range(2):
            text = clean_reply(ask(system, user))
            if text:
                return text
        raise RuntimeError("The model returned an empty reply.")

    def _expert(self, person: Participant, task: str, user: str) -> str:
        return self._call(
            self.ask_expert, f"You are {person.name}.\n{person.persona}{_EXPERT_RULES}{task}", user
        )

    def _expert_all(
        self, jobs: Sequence[Tuple[Participant, str, str]]
    ) -> Iterator[Tuple[Participant, str, Optional[Exception]]]:
        """Run independent expert calls in parallel, yielding results in order."""
        with ThreadPoolExecutor(max_workers=MAX_PARALLEL_CALLS) as pool:
            futures = [(job[0], pool.submit(self._expert, *job)) for job in jobs]
            for person, future in futures:
                try:
                    yield person, future.result(), None
                except Exception as exc:
                    yield person, "", exc

    # --- Turns ---

    def _add(self, kind: str, phase: str, speaker: str, text: str, to: str = "") -> Turn:
        turn = Turn(kind, phase, speaker, text, to)
        self.turns.append(turn)
        return turn

    def _missed(self, phase: str, person: Participant, exc: Exception) -> Turn:
        return self._add("notice", phase, person.name, f"{person.name} missed this turn: {exc}")

    def run(self) -> Iterator[Turn]:
        yield from self._ideas()
        for number in range(1, self.rounds + 1):
            if len(self.participants) > 1:
                yield from self._debate_round(number)
        yield from self._conclude()

    def _ideas(self) -> Iterator[Turn]:
        yield self._add("heading", PHASE_IDEAS, MODERATOR, "1. Ideas from each perspective")
        if self.framing:
            yield self._add("framing", PHASE_IDEAS, MODERATOR, self.framing)

        present, last_error = [], None
        jobs = [(p, _IDEA_TASK, self._brief()) for p in self.participants]
        for person, text, exc in self._expert_all(jobs):
            if exc:
                last_error = exc
                yield self._missed(PHASE_IDEAS, person, exc)
                continue
            parts = parse_sections(text, ("POSITION", "ARGUMENT", "WORRY"))
            person.position = person.initial_position = _one_line(parts.get("POSITION", text))
            present.append(person)
            spoken = [f"**{person.position}**", parts.get("ARGUMENT", ""), parts.get("WORRY", "")]
            yield self._add(
                "idea", PHASE_IDEAS, person.name,
                "\n\n".join(s for s in spoken if s) if "POSITION" in parts else text,
            )
        if not present:
            raise last_error or RuntimeError("No experts took part.")
        # Someone who never stated a position cannot be challenged or vote
        self.participants = present

    def _debate_round(self, number: int) -> Iterator[Turn]:
        yield self._add(
            "heading", PHASE_DEBATE, MODERATOR, f"2. Debate, round {number} of {self.rounds}"
        )
        received: Dict[str, List[Turn]] = {p.name: [] for p in self.participants}

        # One at a time, so that later speakers can react to earlier challenges
        for person in self.participants:
            others = [p.name for p in self.participants if p is not person]
            unchallenged = [n for n in others if not received[n]]
            prompt = f"{self._brief()}\n\n{self.transcript()}\n\n{self._positions()}\n\n"
            if number > 1:
                prompt += (
                    f"This is debate round {number}. Go for the most important disagreement that "
                    "is still open, and bring a new argument.\n"
                )
            if unchallenged and len(unchallenged) < len(others):
                prompt += f"Not challenged yet this round: {', '.join(unchallenged)}.\n"
            prompt += f"You are {person.name}. You can address: {', '.join(others)}."
            try:
                text = self._expert(person, _CHALLENGE_TASK, prompt)
            except Exception as exc:
                yield self._missed(PHASE_DEBATE, person, exc)
                continue

            parts = parse_sections(text, ("TO", "CLAIM", "CHALLENGE", "INSTEAD"))
            named = find_names(parts.get("TO", ""), others) or find_names(text, others)
            target = named[0] if named else min(others, key=lambda n: len(received[n]))
            spoken = text
            if "CHALLENGE" in parts:
                claim = parts.get("CLAIM", "").strip('"“”«» ')
                spoken = "\n\n".join(s for s in (
                    f"> {_one_line(claim)}" if claim else "",
                    parts["CHALLENGE"],
                    parts.get("INSTEAD", ""),
                ) if s)
            turn = self._add("challenge", PHASE_DEBATE, person.name, spoken, to=target)
            received[target].append(turn)
            yield turn

        jobs = []
        context = f"{self._brief()}\n\n{self.transcript()}"
        for person in self.participants:
            if received[person.name]:
                challenges = "\n\n".join(f"[{t.speaker}]\n{t.text}" for t in received[person.name])
                jobs.append((person, _REPLY_TASK, (
                    f"{context}\n\nYOUR CURRENT POSITION:\n{person.position}\n\n"
                    f"CHALLENGES YOU MUST ANSWER NOW:\n\n{challenges}"
                )))
        for person, text, exc in self._expert_all(jobs):
            if exc:
                yield self._missed(PHASE_DEBATE, person, exc)
                continue
            parts = parse_sections(text, ("REPLY", "STANCE", "POSITION NOW"))
            person.last_stance = parse_stance(parts.get("STANCE", ""))
            spoken = parts.get("REPLY", text)
            if person.last_stance == HOLD:
                spoken += "\n\n*Holds their position.*"
            else:
                person.position = _one_line(parts.get("POSITION NOW", person.position))
                verb = "Adjusts" if person.last_stance == ADJUST else "Concedes and changes"
                spoken += f"\n\n*{verb} their position:* **{person.position}**"
            challengers = ", ".join(dict.fromkeys(t.speaker for t in received[person.name]))
            yield self._add("reply", PHASE_DEBATE, person.name, spoken, to=challengers)

    def _moderate(self, extra: str = "") -> Conclusion:
        prompt = f"{self._brief()}\n\n{self.transcript()}\n\n{self._positions()}"
        if self.format_instruction:
            prompt += f"\n\nREQUIRED OUTPUT FORMAT FOR THE CONCLUSION:\n{self.format_instruction}"
        return _parse_conclusion(self._call(
            self.ask_moderator, _MODERATOR_RULES + _CONCLUSION_TASK, prompt + extra
        ))

    def _revise(self, instruction: str) -> Optional[Exception]:
        """Rewrite the conclusion. Keeps the current one if the call fails."""
        try:
            self.conclusion = self._moderate(
                f"\n\nYOUR PROPOSED CONCLUSION:\n{format_conclusion(self.conclusion)}\n\n{instruction}"
            )
        except Exception as exc:
            return exc
        return None

    def _conclude(self) -> Iterator[Turn]:
        yield self._add("heading", PHASE_CONCLUSION, MODERATOR, "3. Conclusion")
        self.conclusion = self._moderate()
        yield self._add(
            "proposal", PHASE_CONCLUSION, MODERATOR,
            f"I propose this conclusion:\n\n{self.conclusion.answer}",
        )

        proposal = format_conclusion(self.conclusion)
        jobs = [(p, _VOTE_TASK, (
            f"{self._brief()}\n\n{self.transcript()}\n\nYOUR CURRENT POSITION:\n{p.position}\n\n"
            f"PROPOSED CONCLUSION:\n{proposal}"
        )) for p in self.participants]
        for person, text, exc in self._expert_all(jobs):
            if exc:
                yield self._missed(PHASE_CONCLUSION, person, exc)
                continue
            parts = parse_sections(text, ("VOTE", "REASON"))
            vote = Vote(person.name, parse_vote(parts.get("VOTE", text)), parts.get("REASON", text))
            self.votes.append(vote)
            yield self._add(
                "vote", PHASE_CONCLUSION, person.name, f"**{VOTE_LABELS[vote.choice]}.** {vote.reason}"
            )

        objections = [v for v in self.votes if v.choice in (RESERVATIONS, DISAGREE)]
        if objections:
            listed = "\n".join(f"- {v.name} ({v.choice}): {v.reason}" for v in objections)
            error = self._revise(
                f"THE EXPERTS' OBJECTIONS:\n{listed}\n\n"
                "Finalise the conclusion. Change it where an objection is well argued. Where you "
                "do not follow an objection, keep your line and record it under STILL DISPUTED."
            )
            if error:
                yield self._add("notice", PHASE_CONCLUSION, MODERATOR,
                                f"The objections could not be worked in: {error}")

        correction = self.review(self.conclusion.answer) if self.review else ""
        if correction:
            error = self._revise(
                f"QUALITY CHECK, CORRECT THIS:\n{correction}\n\n"
                "Fix only these problems. Do not change the decision itself."
            )
            if error:
                yield self._add("notice", PHASE_CONCLUSION, MODERATOR,
                                f"The quality corrections could not be made: {error}")

        yield self._add("final", PHASE_CONCLUSION, MODERATOR, self.conclusion.answer)


def frame_discussion(
    ask: Ask, question: str, expert_names: Sequence[str]
) -> Tuple[str, List[str]]:
    """Let the moderator open the discussion. Returns (opening, chosen names)."""
    text = Discussion._call(
        ask, _MODERATOR_RULES + _FRAMING_TASK,
        f"QUESTION FROM THE USER:\n{question}\n\nAVAILABLE EXPERTS:\n" + ", ".join(expert_names),
    )
    parts = parse_sections(text, ("QUESTION", "TENSIONS", "EXPERTS"))
    opening = "\n\n".join(parts[k] for k in ("QUESTION", "TENSIONS") if k in parts)
    return opening, find_names(parts.get("EXPERTS", ""), expert_names)


# ============================================================
# Presentation (Markdown)
# ============================================================

VOTE_LABELS = {
    AGREE: "Agrees",
    RESERVATIONS: "Agrees with reservations",
    DISAGREE: "Disagrees",
    UNCLEAR: "Gave no clear vote",
}


def format_conclusion(conclusion: Conclusion) -> str:
    """The conclusion in the labelled form the models read and write."""
    values = (conclusion.answer, conclusion.reasons, conclusion.set_aside,
              conclusion.open_disagreements)
    return "\n".join(f"{k}: {v}" for k, v in zip(_CONCLUSION_LABELS, values) if v)


def render_turn(turn: Turn) -> str:
    """One turn as Markdown for the chat view."""
    if turn.kind == "heading":
        return f"### {turn.text}"
    if turn.kind == "notice":
        return f"*{turn.text}*"
    if turn.kind == "final":
        return f"**{turn.speaker}: final conclusion**\n\n{turn.text}"
    action = {"challenge": " challenges ", "reply": " answers "}.get(turn.kind)
    who = f"**{turn.speaker}**{action}**{turn.to}**" if action else f"**{turn.speaker}**"
    return f"{who}\n\n{turn.text}"


def render_outcome(discussion: Discussion) -> str:
    """The conclusion with the reasoning, vote and changes of mind behind it."""
    conclusion = discussion.conclusion
    if conclusion is None:
        return ""
    parts = [conclusion.answer]
    for title, body in (
        ("What settled it", conclusion.reasons),
        ("Set aside", conclusion.set_aside),
        ("Still disputed", conclusion.open_disagreements),
    ):
        if body:
            parts.append(f"#### {title}\n{body}")

    if discussion.votes:
        parts.append("#### The experts' vote on the proposal\n" + "\n".join(
            f"- **{v.name}:** {VOTE_LABELS[v.choice].lower()}" for v in discussion.votes
        ))
    changed = [p for p in discussion.participants if p.position != p.initial_position]
    if changed:
        parts.append("#### Whose position moved\n" + "\n".join(
            f"- **{p.name}:** from “{p.initial_position}” to “{p.position}”" for p in changed
        ))
    return "\n\n".join(parts)
