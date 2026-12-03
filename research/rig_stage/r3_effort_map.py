"""Which MyoSuite muscle columns (R2 effort, left leg) belong to each atlas muscle of the lattice."""
MYO = {'Rectus femoris': ['recfem'], 'Vastus lateralis': ['vaslat'], 'Vastus medialis': ['vasmed'], 'Vastus intermedius': ['vasint'], 'Long head of biceps': ['bflh'],
       'Short head of biceps': ['bfsh'], 'Semitendinosus': ['semiten'], 'Semimembranosus': ['semimem'], 'Gracilis': ['grac'], 'Sartorius': ['sart'], 'Adductor longus': ['addlong'],
       'Adductor brevis': ['addbrev'], 'Adductor magnus': ['addmagDist', 'addmagIsch', 'addmagMid', 'addmagProx'], 'Gluteus maximus': ['glmax1', 'glmax2', 'glmax3'],
       'Gluteus medius': ['glmed1', 'glmed2', 'glmed3'], 'Gluteus minimus': ['glmin1', 'glmin2', 'glmin3'], 'Tensor fasciae': ['tfl'], 'Lateral head of gastrocnemius': ['gaslat'],
       'Medial head of gastrocnemius': ['gasmed'], 'Soleus': ['soleus'], 'Tibialis anterior': ['tibant'], 'Tibialis posterior': ['tibpost'], 'Fibularis longus': ['perlong'],
       'Fibularis brevis': ['perbrev'], 'Iliacus': ['iliacus'], 'Psoas': ['psoas'], 'Piriformis': ['piri']}
def myo_columns(atlas_names, myo_names):
    """For each atlas muscle name, the column indices of its MyoSuite muscles ('<name>_l') in myo_names (empty if none)."""
    out = []
    for nm in atlas_names:
        keys = next((v for k, v in MYO.items() if k.lower() in nm.lower()), [])
        out.append([myo_names.index(k + '_l') for k in keys if k + '_l' in myo_names])
    return out
