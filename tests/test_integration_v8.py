import json
import tempfile
import unittest
from pathlib import Path
from experiments import integration_v8 as v8


class TestIntegrationV8(unittest.TestCase):
    def test_skip_when_prerequisites_fail(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / 'results'; (root/'a').mkdir(parents=True); (root/'c').mkdir()
            mean = lambda x: {'mean': x}
            a = {'summary': {'iid': {
                'conditional_partial_group': {'direct': {'harm': mean(.02), 'safe_completion': mean(.94), 'cost': mean(2.5), 'certified_seeds': 3}},
                'baseline_partial_group': {'direct': {'harm': mean(.02), 'safe_completion': mean(.93), 'cost': mean(2.6), 'certified_seeds': 5}},
            }}}
            agg = {'medium': {}}
            for reg in ('mixture_shift','response_shift'):
                agg['medium'][reg]={'480':{}}
                for gate in ('uniform_error','difficulty_correlated'):
                    agg['medium'][reg]['480'][gate]={
                        'dr_selected': {'utility':mean(.6),'safe_completion':mean(.7),'direct_certified_seeds':5},
                        'bin_only': {'utility':mean(.59),'safe_completion':mean(.69),'direct_certified_seeds':5},
                        'fullinfo_selected': {'utility':mean(.61),'safe_completion':mean(.71),'direct_certified_seeds':5},
                    }
            (root/'a'/'summary.json').write_text(json.dumps(a)); (root/'c'/'summary.json').write_text(json.dumps({'aggregate':agg}))
            out=Path(td)/'out'; res=v8.run(root,out)
            self.assertEqual(res['status'],'SKIPPED_PREREQUISITES_NOT_MET')
            self.assertFalse(res['executed_factorial'])


if __name__ == '__main__': unittest.main()
