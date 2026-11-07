#!/usr/bin/env python
"""LaTeX rows of the prevalence-survey table: the 28 venue papers with LOLv2-Real test results, what each evaluates
(audit/prevalence_survey_venues.json) and what its released LOLv2-Real configuration validates on and keeps
(audit/prevalence_selection.json).

    python audit/prevalence_table.py
"""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CROSS = {'separate': 'no', 'cross (own)': 'yes, own model', 'cross (own, unsupervised)': 'yes, own model (unsup.)',
         'cross (baselines)': 'yes, baselines', 'unclear': 'unclear'}
VALID = {'test': 'test set', 'unclear': 'unclear', 'no_validation': 'none', 'not_trained_on_lol': 'not trained on LOL',
         'no_training_code': 'no training code', 'no_code': 'no code found'}
key = lambda s: re.sub(r'[^a-z0-9]', '', s.lower())[:4]


def tex(s):
    return s.replace('&', r'\&').replace('_', r'\_').replace('%', r'\%')


def main():
    venues = json.load(open(os.path.join(ROOT, 'audit', 'prevalence_survey_venues.json')))['papers']
    sel = {key(p['name']): p for p in json.load(open(os.path.join(ROOT, 'audit', 'prevalence_selection.json')))['papers']}
    assert len(venues) == len(sel) == 28
    for v in sorted(venues, key=lambda p: (p['venue'], p['name'])):
        s = sel[key(v['name'])]
        kept = s['selection'] if s['category'] in ('test', 'unclear', 'no_validation') else '--'
        name = {'Spec': 'RSFNet', 'Even': 'RetinEV'}.get(s['name'][:4], re.sub(r'\s*[(].*', '', s['name']))
        print(f"{name} & {v['venue']} & {'yes' if s['supervised'] else 'no'} & {CROSS[v['category']]} & {VALID[s['category']]} & \\raggedright {tex(kept)} \\tabularnewline")


if __name__ == '__main__':
    main()
