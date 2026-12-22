# Extracted verbatim from notebook cells; do not change scientific formulas.
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from rdkit import Chem, DataStructs
from rdkit.Chem import QED, Crippen, rdMolDescriptors

NUM_ATOMS = 9  # Maximum number of atoms
ATOM_DIM = 4 + 1  # Number of atom types
BOND_DIM = 4 + 1  # Number of bond types
ATOM_MAPPING = {
    "C": 0,
    0: "C",
    "N": 1,
    1: "N",
    "O": 2,
    2: "O",
    "F": 3,
    3: "F",
}
BOND_MAPPING = {
    "SINGLE": 0,
    0: Chem.BondType.SINGLE,
    "DOUBLE": 1,
    1: Chem.BondType.DOUBLE,
    "TRIPLE": 2,
    2: Chem.BondType.TRIPLE,
    "AROMATIC": 3,
    3: Chem.BondType.AROMATIC,
}
EVAL_SAMPLE = 6561
LATENT_DIM = 169

def smiles_to_graph(smiles):
    # Converts SMILES to molecule object
    molecule = Chem.MolFromSmiles(smiles)

    # Initialize adjacency and feature tensor
    adjacency = np.zeros((BOND_DIM, NUM_ATOMS, NUM_ATOMS), "float32")
    features = np.zeros((NUM_ATOMS, ATOM_DIM), "float32")

    # loop over each atom in molecule
    for atom in molecule.GetAtoms():
        i = atom.GetIdx()
        atom_type = ATOM_MAPPING[atom.GetSymbol()]
        features[i] = np.eye(ATOM_DIM)[atom_type]
        # loop over one-hop neighbors
        for neighbor in atom.GetNeighbors():
            j = neighbor.GetIdx()
            bond = molecule.GetBondBetweenAtoms(i, j)
            bond_type_idx = BOND_MAPPING[bond.GetBondType().name]
            adjacency[bond_type_idx, [i, j], [j, i]] = 1

    # Where no bond, add 1 to last channel (indicating "non-bond")
    # Notice: channels-first
    adjacency[-1, np.sum(adjacency, axis=0) == 0] = 1

    # Where no atom, add 1 to last column (indicating "non-atom")
    features[np.where(np.sum(features, axis=1) == 0)[0], -1] = 1

    return adjacency, features


def graph_to_molecule(adjacency, features):

    # RWMol is a molecule object intended to be edited
    molecule = Chem.RWMol()

    # Remove "no atoms" & atoms with no bonds
    keep_idx = np.where(
        (np.argmax(features, axis=1) != ATOM_DIM - 1)
        & (np.sum(adjacency[:-1], axis=(0, 1)) != 0)
    )[0]
    features = features[keep_idx]
    adjacency = adjacency[:, keep_idx, :][:, :, keep_idx]

    # Add atoms to molecule
    for atom_type_idx in np.argmax(features, axis=1):
        atom = Chem.Atom(ATOM_MAPPING[atom_type_idx])
        _ = molecule.AddAtom(atom)

    # Add bonds between atoms in molecule; based on the upper triangles
    # of the [symmetric] adjacency tensor
    (bonds_ij, atoms_i, atoms_j) = np.where(np.triu(adjacency) == 1)
    for (bond_ij, atom_i, atom_j) in zip(bonds_ij, atoms_i, atoms_j):
        if atom_i == atom_j or bond_ij == BOND_DIM - 1:
            continue
        bond_type = BOND_MAPPING[bond_ij]
        molecule.AddBond(int(atom_i), int(atom_j), bond_type)

    # Sanitize the molecule; for more information on sanitization, see
    # https://www.rdkit.org/docs/RDKit_Book.html#molecular-sanitization
    flag = Chem.SanitizeMol(molecule, catchErrors=True)
    # Let's be strict. If sanitization fails, return None
    if flag != Chem.SanitizeFlags.SANITIZE_NONE:
        return None

    return molecule

class GraphGenerator(nn.Module):
    def __init__(self, latent_dim, bond_dim, num_atoms, atom_dim):
        super().__init__()

        self.z_proj = nn.Sequential(
            nn.Linear(latent_dim, 196),
            nn.Tanh(),
            nn.Linear(196, 289),
            nn.Tanh(),
            nn.Linear(289, 576),
            nn.Tanh(),
            nn.Linear(576, 1024),
            nn.Tanh(),
        )

        self.adj_proj = nn.Sequential(
            nn.Linear(1024, int(bond_dim * num_atoms * num_atoms)),
        )

        self.feat_proj = nn.Sequential(
            nn.Linear(1024, int(num_atoms * atom_dim)),
        )

        self.bond_dim = bond_dim
        self.num_atoms = num_atoms
        self.atom_dim = atom_dim

    def forward(self, z):
        batch_size = z.size()[0]

        z = self.z_proj(z)

        adj = self.adj_proj(z).view(
            batch_size, self.bond_dim, self.num_atoms, self.num_atoms
        )
        # Symmetrify tensors in the last two dimensions
        adj = (adj + adj.permute(0, 1, 3, 2)) / 2.
        adj = adj.softmax(axis=1)

        feat = self.feat_proj(z).view(
            batch_size, self.num_atoms, self.atom_dim
        )
        feat = feat.softmax(axis=2)

        return adj, feat

class RelationalGraphConvLayer(nn.Module):
    def __init__(self, bond_dim, atom_dim, latent_dim, bias=True):
        super().__init__()

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        kernel_data = torch.rand(
            1, bond_dim, atom_dim, latent_dim
        ).to(device)
        self.kernel = nn.Parameter(data=kernel_data, requires_grad=True)
        self.is_bias = bias
        if self.is_bias:
            bias_data = torch.rand(
                1, bond_dim, 1, latent_dim
            ).to(device)
            self.bias = nn.Parameter(data=bias_data, requires_grad=True)

    def forward(self, adj, feat):
        feat = torch.matmul(adj, feat[:, None, :, :])
        feat = torch.matmul(feat, self.kernel)
        if self.is_bias:
            feat = feat + self.bias
        feat = feat.mean(dim=1)
        return adj, F.relu(feat)

class GraphDiscriminator(nn.Module):
    def __init__(self, latent_dim, bond_dim, atom_dim):
        super().__init__()

        self.gnn0 = RelationalGraphConvLayer(bond_dim, atom_dim, 64)
        self.gnn1 = RelationalGraphConvLayer(bond_dim, 64, 144)
        self.gnn2 = RelationalGraphConvLayer(bond_dim, 144, 256)
        self.gnn3 = RelationalGraphConvLayer(bond_dim, 256, 529)

        self.mlp = nn.Sequential(
            nn.Linear(529, 225),
            nn.ReLU(True),
            nn.Linear(225, 1),
        )

        self.layer_norm = nn.LayerNorm(529)

    def forward(self, adj, feat):
        adj, feat = self.gnn0(adj, feat)
        adj, feat = self.gnn1(adj, feat)
        adj, feat = self.gnn2(adj, feat)
        adj, feat = self.gnn3(adj, feat)

        x = torch.mean(feat, dim=1)
        x = self.layer_norm(x)
        x = self.mlp(x)

        return x

class MolecularMetrics(object):
    @staticmethod
    def _avoid_sanitization_error(op):
        try:
            return op()
        except ValueError:
            return None

    @staticmethod
    def remap(x, x_min, x_max):
        return (x - x_min) / (x_max - x_min)

    @staticmethod
    def valid_lambda(x):
        return x is not None and Chem.MolToSmiles(x) != ""

    @staticmethod
    def valid_lambda_special(x):
        s = Chem.MolToSmiles(x) if x is not None else ""
        return x is not None and "*" not in s and "." not in s and s != ""

    @staticmethod
    def valid_scores(mols):
        return np.array(
            list(map(MolecularMetrics.valid_lambda_special, mols)), dtype=np.float32
        )

    @staticmethod
    def valid_filter(mols):
        return list(filter(MolecularMetrics.valid_lambda, mols))

    @staticmethod
    def valid_total_score(mols):
        return np.array(
            list(map(MolecularMetrics.valid_lambda, mols)), dtype=np.float32
        ).mean()

    @staticmethod
    def novel_scores(mols):
        return np.array(
            list(
                map(
                    lambda x: MolecularMetrics.valid_lambda(x)
                    and Chem.MolToSmiles(x) not in SMILES,
                    mols,
                )
            )
        )

    @staticmethod
    def novel_filter(mols):
        return list(
            filter(
                lambda x: MolecularMetrics.valid_lambda(x)
                and Chem.MolToSmiles(x) not in SMILES,
                mols,
            )
        )

    @staticmethod
    def novel_total_score(mols):
        return MolecularMetrics.novel_scores(
            MolecularMetrics.valid_filter(mols)
        ).mean()

    @staticmethod
    def unique_scores(mols):
        smiles = list(
            map(
                lambda x: Chem.MolToSmiles(x)
                if MolecularMetrics.valid_lambda(x)
                else "",
                mols,
            )
        )
        return np.clip(
            0.75
            + np.array(
                list(map(lambda x: 1 / smiles.count(x) if x != "" else 0, smiles)),
                dtype=np.float32,
            ),
            0,
            1,
        )

    @staticmethod
    def unique_total_score(mols):
        v = MolecularMetrics.valid_filter(mols)
        s = set(map(lambda x: Chem.MolToSmiles(x), v))
        return 0 if len(v) == 0 else len(s) / len(v)

    @staticmethod
    def natural_product_scores(mols, norm=False):
        # calculating the score
        scores = [
            sum(
                NP_model.get(bit, 0)
                for bit in Chem.rdMolDescriptors.GetMorganFingerprint(
                    mol, 2
                ).GetNonzeroElements()
            )
            / float(max(mol.GetNumAtoms(), 1))
            if mol is not None
            else None
            for mol in mols
        ]

        # preventing score explosion for exotic molecules
        scores = list(
            map(
                lambda score: score
                if score is None
                else (
                    4 + math.log10(score - 4 + 1)
                    if score > 4
                    else (-4 - math.log10(-4 - score + 1) if score < -4 else score)
                ),
                scores,
            )
        )

        scores = np.array(list(map(lambda x: -4 if x is None else x, scores)))
        scores = (
            np.clip(MolecularMetrics.remap(scores, -3, 1), 0.0, 1.0) if norm else scores
        )

        return scores

    @staticmethod
    def quantitative_estimation_druglikeness_scores(mols, norm=False):
        return np.array(
            list(
                map(
                    lambda x: 0 if x is None else x,
                    [
                        MolecularMetrics._avoid_sanitization_error(lambda: QED.qed(mol))
                        if mol is not None
                        else None
                        for mol in mols
                    ],
                )
            )
        )

    @staticmethod
    def water_octanol_partition_coefficient_scores(mols, norm=False):
        scores = [
            MolecularMetrics._avoid_sanitization_error(lambda: Crippen.MolLogP(mol))
            if mol is not None
            else None
            for mol in mols
        ]
        scores = np.array(list(map(lambda x: -3 if x is None else x, scores)))
        scores = (
            np.clip(
                MolecularMetrics.remap(scores, -2.12178879609, 6.0429063424), 0.0, 1.0
            )
            if norm
            else scores
        )

        return scores

    @staticmethod
    def _compute_SAS(mol):
        fp = Chem.rdMolDescriptors.GetMorganFingerprint(mol, 2)
        fps = fp.GetNonzeroElements()
        score1 = 0.0
        nf = 0
        # for bitId, v in fps.items():
        for bitId, v in fps.items():
            nf += v
            sfp = bitId
            score1 += SA_model.get(sfp, -4) * v
        try:
            score1 /= nf
        except:
            score1 = 0.0

        # features score
        nAtoms = mol.GetNumAtoms()
        nChiralCenters = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
        ri = mol.GetRingInfo()
        nSpiro = Chem.rdMolDescriptors.CalcNumSpiroAtoms(mol)
        nBridgeheads = Chem.rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
        nMacrocycles = 0
        for x in ri.AtomRings():
            if len(x) > 8:
                nMacrocycles += 1

        sizePenalty = nAtoms**1.005 - nAtoms
        stereoPenalty = math.log10(nChiralCenters + 1)
        spiroPenalty = math.log10(nSpiro + 1)
        bridgePenalty = math.log10(nBridgeheads + 1)
        macrocyclePenalty = 0.0

        # ---------------------------------------
        # This differs from the paper, which defines:
        #  macrocyclePenalty = math.log10(nMacrocycles+1)
        # This form generates better results when 2 or more macrocycles are present
        if nMacrocycles > 0:
            macrocyclePenalty = math.log10(2)

        score2 = (
            0.0
            - sizePenalty
            - stereoPenalty
            - spiroPenalty
            - bridgePenalty
            - macrocyclePenalty
        )

        # correction for the fingerprint density
        # not in the original publication, added in version 1.1
        # to make highly symmetrical molecules easier to synthetise
        score3 = 0.0
        if nAtoms > len(fps):
            score3 = math.log(float(nAtoms) / len(fps)) * 0.5

        sascore = score1 + score2 + score3

        # need to transform "raw" value into scale between 1 and 10
        min = -4.0
        max = 2.5
        sascore = 11.0 - (sascore - min + 1) / (max - min) * 9.0
        # smooth the 10-end
        if sascore > 8.0:
            sascore = 8.0 + math.log(sascore + 1.0 - 9.0)
        if sascore > 10.0:
            sascore = 10.0
        elif sascore < 1.0:
            sascore = 1.0

        return sascore

    @staticmethod
    def synthetic_accessibility_score_scores(mols, norm=False):
        scores = [
            MolecularMetrics._compute_SAS(mol) if mol is not None else None
            for mol in mols
        ]
        scores = np.array(list(map(lambda x: 10 if x is None else x, scores)))
        scores = (
            np.clip(MolecularMetrics.remap(scores, 5, 1.5), 0.0, 1.0)
            if norm
            else scores
        )

        return scores

    @staticmethod
    def diversity_scores(mols):
        rand_smiles = np.random.choice(SMILES, 100)
        fps = [Chem.rdMolDescriptors.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(sml), 4, nBits=2048) for sml in rand_smiles]

        scores = np.array(
            list(map(lambda x: MolecularMetrics.__compute_diversity(x, fps) if x is not None else 0, mols)))
        scores = np.clip(MolecularMetrics.remap(scores, 0.9, 0.945), 0.0, 1.0)

        return scores

    @staticmethod
    def __compute_diversity(mol, fps):
        ref_fps = Chem.rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 4, nBits=2048)
        dist = DataStructs.BulkTanimotoSimilarity(ref_fps, fps, returnDistance=True)
        score = np.mean(dist)
        return score

    @staticmethod
    def drugcandidate_scores(mols):
        scores = (
            MolecularMetrics.constant_bump(
                MolecularMetrics.water_octanol_partition_coefficient_scores(
                    mols, norm=True
                ),
                0.210,
                0.945,
            )
            + MolecularMetrics.synthetic_accessibility_score_scores(mols, norm=True)
            + MolecularMetrics.novel_scores(mols)
            + (1 - MolecularMetrics.novel_scores(mols)) * 0.3
        ) / 4

        return scores

    @staticmethod
    def constant_bump(x, x_low, x_high, decay=0.025):
        return np.select(
            condlist=[x <= x_low, x >= x_high],
            choicelist=[
                np.exp(-((x - x_low) ** 2) / decay),
                np.exp(-((x - x_high) ** 2) / decay),
            ],
            default=np.ones_like(x),
        )

SMILES = []
NP_model = {}
SA_model = {}
