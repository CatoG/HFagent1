"""Tests for the expert discussion engine, using scripted models."""

import unittest

from discussion import (
    ADJUST, AGREE, DISAGREE, HOLD, RESERVATIONS, UNCLEAR,
    Discussion, Participant,
    choose_panel, clean_reply, find_names, frame_discussion,
    parse_sections, parse_stance, parse_vote, render_outcome, render_turn,
)

CONCLUSION = (
    "CONCLUSION: Run a pilot.\nDECISIVE ARGUMENTS: Lawyer's risk point.\n"
    "SET ASIDE: Full rollout.\nSTILL DISPUTED: The cost."
)


class ScriptedTable:
    """Plays all experts and the moderator, and records the prompts."""

    def __init__(self, replies=None):
        self.calls = []
        self.replies = replies or {}   # (name, phase) -> reply or exception

    def phase(self, system):
        for marker, phase in (("opening round", "idea"), ("debate round", "challenge"),
                              ("have challenged you", "reply"), ("VOTE:", "vote")):
            if marker in system:
                return phase
        return "conclusion"

    def expert(self, system, user):
        name = system.split("You are ", 1)[1].split(".", 1)[0]
        phase = self.phase(system)
        self.calls.append((name, phase, user))
        default = {
            "idea": f"POSITION: {name} idea\nARGUMENT: because\nWORRY: risk",
            "challenge": "TO: Lawyer\nCLAIM: it is fine\nCHALLENGE: It is not.\nINSTEAD: Wait."
            if name != "Lawyer" else
            "TO: Accountant\nCLAIM: too dear\nCHALLENGE: It pays off.\nINSTEAD: Invest.",
            "reply": "REPLY: No.\nSTANCE: HOLD\nPOSITION NOW: same",
            "vote": "VOTE: AGREE\nREASON: Fine.",
        }[phase]
        reply = self.replies.get((name, phase), default)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def moderator(self, system, user):
        self.calls.append(("Moderator", "conclusion", user))
        return self.replies.get(("Moderator", "conclusion"), CONCLUSION)

    def prompts(self, name, phase):
        return [user for n, p, user in self.calls if (n, p) == (name, phase)]


def make(table, names=("Accountant", "Lawyer", "Artist"), **kwargs):
    kwargs.setdefault("rounds", 1)
    return Discussion(
        question="Should we?", participants=[Participant(n.lower(), n, "") for n in names],
        ask_expert=table.expert, ask_moderator=table.moderator, **kwargs,
    )


class TestParsing(unittest.TestCase):
    def test_sections_with_markdown_decoration(self):
        text = "**POSITION NOW:** Go\n## Reply: Yes\nmore\n**STANCE: HOLD**"
        self.assertEqual(
            parse_sections(text, ("REPLY", "STANCE", "POSITION NOW")),
            {"POSITION NOW": "Go", "REPLY": "Yes\nmore", "STANCE": "HOLD"},
        )

    def test_votes(self):
        for text, expected in (
            ("AGREE", AGREE), ("I disagree", DISAGREE), ("RESERVATIONS", RESERVATIONS),
            ("Agree with reservations", RESERVATIONS), ("Hmm", UNCLEAR),
        ):
            self.assertEqual(parse_vote(text), expected, text)

    def test_unknown_stance_is_not_a_change_of_mind(self):
        self.assertEqual(parse_stance(""), HOLD)
        self.assertEqual(parse_stance("Adjusted"), ADJUST)

    def test_thinking_is_removed(self):
        self.assertEqual(clean_reply("<think>secret</think>Hi"), "Hi")
        self.assertEqual(clean_reply("secret</think>Hi"), "Hi")

    def test_names_in_order_and_whole_words(self):
        self.assertEqual(find_names("Lawyer, then artist", ["Artist", "Lawyer"]), ["Lawyer", "Artist"])
        self.assertEqual(find_names("Artistic", ["Artist"]), [])


class TestPanel(unittest.TestCase):
    ALL = ["creative", "technical", "research", "security", "doris", "lawyer"]

    def test_small_team_takes_part_in_full_even_personas(self):
        self.assertEqual(choose_panel(["doris", "lawyer"], ["lawyer"], max_size=4), ["doris", "lawyer"])

    def test_large_team_is_topped_up_without_personas(self):
        panel = choose_panel(self.ALL, ["technical"], max_size=4)
        self.assertEqual(len(panel), 3)
        self.assertEqual(panel[0], "technical")
        self.assertNotIn("doris", panel)

    def test_required_expert_survives_the_cap(self):
        panel = choose_panel(self.ALL, ["creative"], ["lawyer", "technical", "security"],
                             must_include=["research"], max_size=3)
        self.assertEqual(panel, ["research", "lawyer", "technical"])


class TestDiscussion(unittest.TestCase):
    def test_order_ideas_debate_conclusion(self):
        discussion = make(ScriptedTable())
        kinds = [t.kind for t in discussion.run()]
        self.assertEqual(kinds, (
            ["heading"] + ["idea"] * 3 + ["heading"] + ["challenge"] * 3 + ["reply"] * 2
            + ["heading", "proposal"] + ["vote"] * 3 + ["final"]
        ))

    def test_ideas_are_independent_but_the_debate_is_not(self):
        table = ScriptedTable()
        list(make(table).run())
        for name in ("Accountant", "Lawyer", "Artist"):
            self.assertNotIn("idea", table.prompts(name, "idea")[0])
            self.assertIn("Lawyer idea", table.prompts(name, "challenge")[0])
        # The last speaker has heard the earlier challenges
        self.assertIn("It pays off.", table.prompts("Artist", "challenge")[0])

    def test_only_challenged_experts_answer_and_they_see_every_challenge(self):
        table = ScriptedTable()
        discussion = make(table)
        list(discussion.run())
        self.assertEqual(table.prompts("Artist", "reply"), [])
        self.assertEqual(
            [t.to for t in discussion.turns if t.kind == "reply" and t.speaker == "Lawyer"],
            ["Accountant, Artist"],
        )

    def test_change_of_mind_carries_into_the_conclusion(self):
        table = ScriptedTable({("Lawyer", "reply"):
                               "REPLY: Fair.\nSTANCE: CONCEDE\nPOSITION NOW: Pilot first"})
        discussion = make(table)
        list(discussion.run())
        self.assertIn("- Lawyer: Pilot first", table.prompts("Moderator", "conclusion")[0])
        self.assertIn("from “Lawyer idea” to “Pilot first”", render_outcome(discussion))
        self.assertNotIn("**Accountant:** from", render_outcome(discussion))

    def test_expert_cannot_challenge_themselves(self):
        table = ScriptedTable({("Accountant", "challenge"): "TO: Accountant\nCHALLENGE: Hm."})
        discussion = make(table)
        list(discussion.run())
        turn = next(t for t in discussion.turns if t.kind == "challenge")
        self.assertNotEqual(turn.to, "Accountant")

    def test_objection_reaches_the_moderator(self):
        table = ScriptedTable({("Artist", "vote"): "VOTE: DISAGREE\nREASON: It lacks soul."})
        list(make(table).run())
        prompts = table.prompts("Moderator", "conclusion")
        self.assertEqual(len(prompts), 2)
        self.assertIn("It lacks soul.", prompts[1])

    def test_no_objection_means_no_rewrite(self):
        table = ScriptedTable()
        list(make(table).run())
        self.assertEqual(len(table.prompts("Moderator", "conclusion")), 1)

    def test_quality_check_triggers_one_correction(self):
        table = ScriptedTable()
        list(make(table, review=lambda answer: "Too long").run())
        prompts = table.prompts("Moderator", "conclusion")
        self.assertEqual(len(prompts), 2)
        self.assertIn("Too long", prompts[1])

    def test_one_failing_expert_does_not_stop_the_discussion(self):
        table = ScriptedTable({("Artist", "idea"): RuntimeError("429")})
        discussion = make(table)
        kinds = [t.kind for t in discussion.run()]
        self.assertIn("notice", kinds)
        self.assertEqual(kinds[-1], "final")
        self.assertEqual([v.name for v in discussion.votes], ["Accountant", "Lawyer"])

    def test_total_failure_raises_the_original_error(self):
        table = ScriptedTable({(n, "idea"): RuntimeError("429")
                               for n in ("Accountant", "Lawyer", "Artist")})
        with self.assertRaisesRegex(RuntimeError, "429"):
            list(make(table).run())

    def test_unlabelled_replies_are_still_shown(self):
        table = ScriptedTable({
            ("Artist", "idea"): "Paint it black.",
            ("Artist", "challenge"): "Lawyer, you are wrong.",
            ("Moderator", "conclusion"): "Just do it.",
        })
        discussion = make(table)
        shown = [render_turn(t) for t in discussion.run()]
        self.assertIn("**Artist**\n\nPaint it black.", shown)
        self.assertIn("**Artist** challenges **Lawyer**\n\nLawyer, you are wrong.", shown)
        self.assertEqual(discussion.conclusion.answer, "Just do it.")

    def test_framing_returns_opening_and_experts(self):
        opening, names = frame_discussion(
            lambda s, u: "QUESTION: Q?\nTENSIONS: Cost.\nEXPERTS: Lawyer, Artist",
            "Q", ["Artist", "Doris", "Lawyer"],
        )
        self.assertEqual(opening, "Q?\n\nCost.")
        self.assertEqual(names, ["Lawyer", "Artist"])


if __name__ == "__main__":
    unittest.main()
