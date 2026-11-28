import unittest
from types import SimpleNamespace

import numpy as np

from response_context import ContextHead, family_key


class GeneralDefenseContextTests(unittest.TestCase):
    def test_variant_and_simulator_names_match_the_replay_family(self):
        head=object.__new__(ContextHead)
        head.family_ids={'goblinbarrel':1,'skeletonarmy':2}
        focus=SimpleNamespace(name='goblin-barrel',x=3500,y=6200,first_y=6400)
        events=[dict(side='opponent',card='SkeletonArmy',x=4500,y=17000,seconds=3),
                dict(side='opponent',card='GoblinBarrel_EV1',x=2500,y=6500,seconds=5)]
        ids,nums=head.encode(focus,events,['the-log'],120)
        self.assertEqual(ids.tolist(),[1,0,0,0,1,2,0])
        self.assertAlmostEqual(float(nums[2]),20/800)
        np.testing.assert_array_equal(nums[-8:],[0,0,0,0,0,0,0,1])
        self.assertNotEqual(family_key('suspicious-bush'),family_key('goblin-barrel'))

    def test_unseen_family_uses_unknown_embedding(self):
        head=object.__new__(ContextHead)
        head.family_ids={'':0}
        focus=SimpleNamespace(name='unrecognized',x=5000,y=10200,first_y=13400)
        ids,_=head.encode(focus,[],[],300)
        self.assertFalse(ids.any())


if __name__=='__main__':
    unittest.main()
