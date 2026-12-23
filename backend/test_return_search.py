import unittest
from dataclasses import replace

from backend.identity.association import Candidate
from backend.identity.return_search import ReturnSearch
from backend.test_selected_target import evidence


class ReturnTests(unittest.TestCase):
    def setUp(self):
        self.search = ReturnSearch()
        self.selected = replace(evidence(), torso=(.25,.30,.45), feet_visible=False)

    def sample(self, t, score=.73, track=8, camera='C1', other=None, point=None):
        vector = (score,(1-score**2)**.5) + (0.,)*510
        key = ('run',camera,'s1',track,0)
        candidate = Candidate(key,vector,point,t,1.)
        colours = {track:(.26,.30,.44)}
        if other is not None:
            colours[3] = other
        return self.search.evaluate(self.selected,[candidate],colours,t)

    def test_front_back_return_without_starting_ground_point(self):
        for t in (15.,15.2):
            self.assertIsNone(self.sample(t))
        result = self.sample(15.4,point=(3.,2.))
        self.assertEqual(result['key'][3],8)
        self.assertEqual(result['status'],'candidate')
        self.assertFalse(result['confirmed'])

    def test_no_cross_camera_or_colour_only_match(self):
        for i in range(6):
            self.assertIsNone(self.sample(i*.2,camera='C2'))
        for i in range(6):
            self.assertIsNone(self.sample(i*.2,score=.4))

    def test_similar_bystander_resets_streak_even_without_embedding(self):
        for i in range(5):
            other = self.selected.torso if i == 2 else None
            self.assertIsNone(self.sample(i*.2,other=other))

    def test_changed_id_gap_and_jump_do_not_accumulate(self):
        for i in range(6):
            self.assertIsNone(self.sample(i*.2,track=i))
        self.assertIsNone(self.sample(3.,point=(1.,1.)))
        self.assertIsNone(self.sample(3.2,point=(1.,1.)))
        self.assertIsNone(self.sample(3.4,point=(10.,1.)))
