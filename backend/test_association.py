import unittest
from backend.identity.association import Candidate,CandidateAssociator
from backend.identity.scoring import normalize_embedding


class AssociationTests(unittest.TestCase):
    def test_never_confirms_unverified_and_requires_repeated_observations(self):
        v=normalize_embedding([1]+[0]*511); refs=(v,)*5
        a=CandidateAssociator()
        for t in (1,1.1,1.2):
            result=a.evaluate('C2',[Candidate(('C2',1),v,(0,0),t,.9)],refs)
        self.assertEqual(result['status'],'candidate'); self.assertFalse(result['confirmed'])
        a.reset()
        for t in (1,1.1,1.2):
            result=a.evaluate('C2',[Candidate(('C2',1),v,(0,0),t,.9)],refs,
                              (0,0),1,.1,True,True)
        self.assertEqual(result['status'],'eligible'); self.assertFalse(result['confirmed'])

    def test_ambiguity_and_impossible_jump_are_rejected(self):
        v=normalize_embedding([1]+[0]*511); refs=(v,)*5; a=CandidateAssociator()
        candidates=[Candidate(('a',1),v,(0,0),1,.9),Candidate(('a',2),v,(0,0),1,.9)]
        self.assertEqual(a.evaluate('a',candidates,refs)['status'],'unresolved')
        self.assertEqual(a.evaluate('a',[Candidate(('a',1),v,(100,0),1,.9)],refs,(0,0),0,.1,True,True)['status'],'unresolved')

    def test_missing_spatial_evidence_never_becomes_eligible(self):
        v=normalize_embedding([1]+[0]*511); a=CandidateAssociator()
        for t in (1,1.1,1.2):
            result=a.evaluate('C2',[Candidate(('C2',1),v,None,t,.9)],(v,)*5,
                              (0,0),0,.1,True,True)
        self.assertEqual(result['status'],'candidate')
