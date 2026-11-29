import unittest
import numpy as np,pandas as pd
from data_source import synthetic_impressions
from train import split_by_date,features,scores
from real_benchmark import grouped_parts,real_features,FEATURES
class EvaluationTests(unittest.TestCase):
 def test_date_boundaries_are_disjoint(self):
  parts=split_by_date(synthetic_impressions(5000,42))
  self.assertLess(parts[0].timestamp.max(),parts[1].timestamp.min())
  self.assertLess(parts[1].timestamp.max(),parts[2].timestamp.min())
  self.assertNotIn('click',features(parts[0]).columns)
  with self.assertRaises(ValueError):split_by_date(parts[2].iloc[:1])
 def test_group_split_and_excluded_identifiers(self):
  frame=pd.DataFrame({'ad_id':np.repeat(np.arange(40),3),'click':np.tile([0,0,1],40),**{k:np.zeros(120) for k in FEATURES},'user_id':1,'impression':99})
  parts=grouped_parts(frame)
  groups=[set(p.ad_id) for p in parts.values()]
  for a,b in ((0,1),(0,2),(1,2)):self.assertFalse(groups[a]&groups[b])
  self.assertEqual(sum(map(len,parts.values())),120)
  self.assertEqual(list(real_features(frame)),FEATURES)
 def test_constant_ranking_lift_and_logloss(self):
  y=pd.Series([0,0,0,1]);r=scores(y,np.repeat(.25,4))
  self.assertEqual(r['top_decile_lift'],1)
  self.assertAlmostEqual(r['roc_auc'],.5)

 def test_small_training_run_selects_before_final_evaluation(self):
  import tempfile,json
  from pathlib import Path
  from train import run
  with tempfile.TemporaryDirectory() as d:
   report=run(synthetic_impressions(3000,43),Path(d),'Synthetic test fixture')
   self.assertEqual(report['selected_by_validation_log_loss'],min(report['validation'],key=lambda n:report['validation'][n]['log_loss']))
   self.assertTrue((Path(d)/'calibration.png').exists())
   self.assertEqual(set(report['test']),{'constant_baseline','logistic_regression','boosted_trees'})
