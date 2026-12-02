"""D2 helper (plan v8 14.20): which labels count as bone, so metal artifacts keep them (elsewhere -> unknown). From the
ontology and the label tree, not a list: a label is bone if its UBERON term is part (is_a / part_of) of the skeletal
system (UBERON:0001434), or the label tree places it under "skeletal element" (hip: its SNOMED term is the hip region).
Writes data/bone_values.json.  args: <label_tree.json> <uberon.obo>"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_tree import parse_obo, ancestors

if __name__ == '__main__':
    J = json.load(open(sys.argv[1])); T = parse_obo(sys.argv[2]); SK = 'UBERON:0001434'
    sk = {l: d['value'] for l, d in J['leaves'].items()
          if d['terms'] and SK in set().union(*[ancestors(T, [x[0]], ('isa', 'partof')) for x in d['terms']])}
    se = [n['id'] for n in J['nodes'] if n['name'] == 'skeletal element'][0]
    add = {l: J['leaves'][l]['value'] for l, p in J['paths'].items() if se in p and l not in sk}
    print(len(sk), 'by ontology; added by the tree:', add); sk.update(add)
    json.dump(dict(note='labels part of the skeletal system by their UBERON term, or under "skeletal element" in the label tree (bone_labels.py)',
                   values=sorted(sk.values()), names=sorted(sk)),
              open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'bone_values.json'), 'w'), indent=1)
