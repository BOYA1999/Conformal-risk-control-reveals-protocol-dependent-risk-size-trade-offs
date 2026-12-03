import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv, global_mean_pool

HERE=Path(__file__).resolve().parent
INPUTS=HERE/"inputs"
OUTPUTS=HERE/"outputs"
SALT="molxai-crc-k4_2ar-v1"
RDLogger.DisableLog("rdApp.*")

class GCN(nn.Module):
    def __init__(self, input_dim, model_dim, n_layers, concat_conv_layers, dropout_rate, fc_hidden_dim, num_fc_layers, use_hooks=False):
        super().__init__()
        self.conv_layers = nn.ModuleList([GCNConv(input_dim, model_dim)])
        self.conv_layers.extend(GCNConv(model_dim, model_dim) for _ in range(1, n_layers))
        self.concat_conv_layers = bool(concat_conv_layers)
        self.use_hooks = use_hooks
        self.final_conv_acts = None
        self.final_conv_grads = None
        fc_input_dim = model_dim * n_layers if self.concat_conv_layers else model_dim
        layers = []
        for _ in range(num_fc_layers):
            layers.extend([nn.Linear(fc_input_dim, fc_hidden_dim), nn.ReLU(), nn.Dropout(dropout_rate)])
            fc_input_dim = fc_hidden_dim
        self.fc_stack = nn.Sequential(*layers)
        self.fc_output = nn.Linear(fc_hidden_dim, 1)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, data):
        x = data.x
        outputs = []
        for conv in self.conv_layers:
            x = F.relu(conv(x, data.edge_index))
            x = self.dropout(x)
            outputs.append(x)
        combined = torch.cat(outputs, dim=1) if self.concat_conv_layers else x
        if self.use_hooks:
            self.final_conv_acts = combined
            if combined.requires_grad:
                combined.register_hook(self._save_grads)
        pooled = global_mean_pool(combined, data.batch)
        return self.fc_output(self.fc_stack(self.dropout(pooled)))

    def _save_grads(self, grad):
        self.final_conv_grads = grad

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")

def one_hot(value, values, default=None):
    if value not in values:
        if default is None:
            raise ValueError(f"unsupported value {value}")
        value = default
    return [value == item for item in values]

def atom_features(atom):
    elements = ["Br", "C", "Cl", "F", "H", "I", "N", "O", "P", "S", "Unknown"]
    hybrids = [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ]
    values = []
    values += one_hot(atom.GetSymbol(), elements, "Unknown")
    values += one_hot(atom.GetDegree(), list(range(11)))
    values += one_hot(atom.GetImplicitValence(), list(range(7)), 6)
    values += [atom.GetFormalCharge(), atom.GetNumRadicalElectrons()]
    values += one_hot(atom.GetHybridization(), hybrids, Chem.rdchem.HybridizationType.SP3D2)
    values += [atom.GetIsAromatic()]
    values += one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3, 4], 4)
    if len(values) != 42:
        raise RuntimeError(f"atom feature width {len(values)} != 42")
    return values

def graph_from_smiles(smiles, identifier=None, label=None):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    edges = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([[i, j], [j, i]])
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.empty((2, 0), dtype=torch.long)
    x = torch.tensor([atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float32)
    data = Data(x=x, edge_index=edge_index)
    if identifier is not None:
        data.id = str(identifier)
    if label is not None:
        data.y = torch.tensor([float(label)], dtype=torch.float32)
    return data, mol

def load_model(use_hooks=False, device="cpu"):
    checkpoint = torch.load(INPUTS / "best_model_gcn_split_close_set.pth", map_location="cpu", weights_only=False)
    hp = checkpoint["hyperparams"]
    model = GCN(
        input_dim=42,
        model_dim=hp["model_dim"],
        n_layers=hp["n_layers"],
        concat_conv_layers=hp.get("concat_conv_layers", 1),
        dropout_rate=hp["dropout_rate"],
        fc_hidden_dim=hp["fc_hidden_dim"],
        num_fc_layers=hp["num_fc_layers"],
        use_hooks=use_hooks,
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, hp

def input_manifest():
    expected = {
        "k4_2ar_split.parquet": (531373003, "42e27f2ef90e36c636018a300984f1fca09889951483236dba1f17c8dce06db7"),
        "k4_2ar_labels.parquet": (18366664, "2b8e6cb4bfdaa8c180695d6df405c8dde8c3c25cdeda52481fb03f0ad45114cb"),
        "best_model_gcn_split_close_set.pth": (2982101, "1548a2942559b3c4705f95b510cc3dba30d23107e7f8d4ef1a76c04ad23b9c4b"),
    }
    rows = []
    for name, (size, digest) in expected.items():
        path = INPUTS / name
        actual_size = path.stat().st_size
        actual_digest = sha256_file(path)
        rows.append({"file": name, "bytes": actual_size, "sha256": actual_digest, "pass": actual_size == size and actual_digest == digest})
    if not all(row["pass"] for row in rows):
        raise RuntimeError("input hash or size mismatch")
    return rows

def selection_hash(identifier):
    return hashlib.sha256(f"{identifier}|{SALT}".encode()).hexdigest()

def eligible_positive_rows():
    labels = pq.read_table(INPUTS / "k4_2ar_labels.parquet").to_pandas()
    split = pq.read_table(INPUTS / "k4_2ar_split.parquet", columns=["ID", "split", "split_close_set"]).to_pandas()
    split = split.drop_duplicates("ID", keep="first")
    joined = labels.merge(split, on="ID", how="left", validate="one_to_one")
    selected = []
    eligibility = {"parsed": 0, "atom_count_match": 0, "binary_nonconstant_reference": 0, "eligible": 0}
    for row in joined.loc[joined["split"].isin(["val", "test"])].itertuples(index=False):
        mol = Chem.MolFromSmiles(row.smiles)
        if mol is None:
            continue
        eligibility["parsed"] += 1
        truth = np.asarray(row.y_true, dtype=np.int8)
        atom_match = len(truth) == mol.GetNumAtoms()
        binary_nonconstant = set(truth.tolist()) == {0, 1}
        eligibility["atom_count_match"] += int(atom_match)
        eligibility["binary_nonconstant_reference"] += int(binary_nonconstant)
        if atom_match and binary_nonconstant:
            eligibility["eligible"] += 1
            selected.append(row)
    eligible = pd.DataFrame(selected, columns=joined.columns)
    return eligible, eligibility

def freeze_slice():
    eligible, audit = eligible_positive_rows()
    rows = []
    for split_name in ["val", "test"]:
        pool = eligible.loc[eligible["split"] == split_name].copy()
        pool["selection_hash"] = pool.ID.map(selection_hash)
        pool = pool.sort_values(["selection_hash", "ID"], kind="stable").head(512)
        if len(pool) != 512:
            raise RuntimeError(f"fewer than 512 eligible {split_name} positives")
        for rank, row in enumerate(pool.itertuples(index=False), start=1):
            truth = np.asarray(row.y_true, dtype=np.int8)
            rows.append({
                "split": split_name,
                "selection_rank": rank,
                "selection_hash": row.selection_hash,
                "ID": str(row.ID),
                "n_atoms": int(len(truth)),
                "reference_atoms": int(truth.sum()),
                "reference_fraction": float(truth.mean()),
            })
    frame = pd.DataFrame(rows)
    frame.to_parquet(OUTPUTS / "selected_slice.parquet", index=False)
    audit.update({
        "eligible_by_split": {str(k): int(v) for k, v in eligible.groupby("split").size().items()},
        "selected_by_split": {str(k): int(v) for k, v in frame.groupby("split").size().items()},
        "selected_reference_fraction_mean": float(frame.reference_fraction.mean()),
        "selected_reference_fraction_range": [float(frame.reference_fraction.min()), float(frame.reference_fraction.max())],
    })
    write_json(OUTPUTS / "slice_audit.json", audit)
    return eligible, frame

def random_scores(identifier, n_atoms):
    values = []
    for atom_index in range(n_atoms):
        digest = hashlib.sha256(f"{identifier}|{atom_index}|{SALT}|random".encode()).digest()
        values.append(int.from_bytes(digest[:8], "big") / 2**64)
    return np.asarray(values, dtype=float)
