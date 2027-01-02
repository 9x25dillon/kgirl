import unittest
from scissors import back, columns, halves, join, lift
from ways import reckon


class ScissorsTests(unittest.TestCase):
    def test_a_sum_cut_in_two_works_itself_out_and_rejoins(self):
        s = "12*4 + 6"; a, b = halves(s, 5, "reckon"); self.assertEqual((a, b), ("12*4", "+ 6")); self.assertEqual(reckon(a), "48")
        self.assertEqual(reckon(join(a, b, "reckon", "reckon")[0]), reckon(s)); self.assertEqual(reckon(join(b, a, "reckon", "reckon")[0]), reckon(s))
        self.assertEqual(halves("15% of 240", 4, "reckon"), ["15%", "of 240"]); self.assertEqual(join("15%", "of 240", "reckon", "reckon")[0], "15% of 240")
        self.assertEqual(reckon(join("48", "10", "reckon", "reckon")[0]), "58"); self.assertIsNone(halves("42", 1, "reckon")); self.assertEqual(halves("(1+2)*3", 2, "reckon"), ["(1+2)", "*3"])

    def test_every_cut_of_a_sum_can_be_put_back_right(self):
        for s in ("2+3*4", "10 - 2 - 3", "100/5/2", "(1+2)*(3+4)-5", "-5 + 3"):
            for p in range(len(s)):
                h = halves(s, p, "reckon")
                if h: self.assertEqual(reckon(join(*h, "reckon", "reckon")[0]), reckon(s), (s, p, h))

    def test_drawing_round_words_takes_whole_words(self):
        t = "the quick brown fox jumps"; self.assertEqual(lift(t, [[5, 14]], "talk"), ["the fox jumps", "quick brown", 4])
        self.assertIsNone(lift(t, [[3, 4]], "talk")); self.assertIsNone(lift(t, [], "talk"))

    def test_a_square_over_several_lines(self):
        t = "aaa bbb ccc\nddd eee fff\nggg hhh iii"; rest, cut, at = lift(t, [[4, 7], [16, 19]], "talk")
        self.assertEqual((rest, cut, at), ("aaa ccc\nddd fff\nggg hhh iii", "bbb\neee", 4))

    def test_whole_lines_and_code_keep_their_shape(self):
        t = "def f():\n    x = 1\n    y = 2\n    return x"; rest, cut, _ = lift(t, [[9, 18], [19, 28]], "code")
        self.assertEqual(cut, "    x = 1\n    y = 2"); self.assertIn("    return x", rest)
        a, b = halves(t, 9, "code"); self.assertEqual(join(a, b, "code", "code")[0], t)

    def test_nothing_is_lost(self):
        t = "one two three\nfour five six\nseven eight"
        for p in range(len(t)):
            h = halves(t, p, "talk")
            if h: self.assertEqual(" ".join(h).split(), t.split())
        for a in range(len(t)):
            for b in range(a, len(t)):
                r = lift(t, [[a, b]], "talk")
                if r: self.assertEqual(sorted((r[0] + " " + r[1]).split()), sorted(t.split()), (a, b, r))

    def test_downwards_through_lines(self):
        self.assertEqual(columns("ab cd\nef gh", [[0, 3, 5], [6, 9, 11]], "talk"), ["ab\nef", "cd\ngh"])

    def test_positions_count_like_the_screen_does(self):
        self.assertEqual(halves("🌸🌸 petals fall", 5, "talk"), ["🌸🌸", "petals fall"]); self.assertEqual(lift("🌸 a b", [[3, 4]], "talk")[1], "a")

    def test_a_piece_slots_back_where_it_came_from(self):
        for t, k, r in (("the quick brown fox", "talk", [4, 9]), ("def f():\n    a = 1\n    b = 2\n    return a", "code", [9, 18]), ("one two.", "talk", [4, 7]), ("a\nb\nc", "code", [0, 1])):
            rest, cut, at = lift(t, [r], k); self.assertEqual(back(rest, cut, at, k), t)


if __name__ == "__main__": unittest.main()
