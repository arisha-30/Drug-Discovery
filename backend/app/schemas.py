"""Public data contracts visible in OpenAPI."""
from pydantic import BaseModel, Field

class Resource(BaseModel):
    loaded: bool
    file: str
    message: str
    sha256: str | None = None

class ModelStatus(BaseModel):
    ready: bool
    device: str
    resources: dict[str, Resource]
    latent_dim: int
    max_atoms: int
    atom_types: list[str]
    bond_types: list[str]
    checkpoint_sha256: str | None

class AtomData(BaseModel):
    id: str
    index: int = Field(description='Final RDKit atom index, before canonical SMILES reordering')
    raw_index: int = Field(description='Original model slot; maps final atom back to its tensor row')
    element: str
    component: int = Field(description='Zero-based disconnected-component identifier')
    charge: int
    aromatic: bool
    hydrogens: int
    degree: int

class Position(BaseModel):
    x: float
    y: float

class AtomNode(BaseModel):
    data: AtomData
    position: Position

class BondData(BaseModel):
    id: str
    source: str
    target: str
    bond_type: str
    order: float
    aromatic: bool

class BondEdge(BaseModel):
    data: BondData

class MolecularGraph(BaseModel):
    nodes: list[AtomNode]
    edges: list[BondEdge]

class RawTensors(BaseModel):
    adjacency: list[list[list[float]]] = Field(description='Generator probabilities, shape [5,9,9]; channels SINGLE, DOUBLE, TRIPLE, AROMATIC, no-bond')
    features: list[list[float]] = Field(description='Generator probabilities, shape [9,5]; columns C,N,O,F,padding')
    discrete_adjacency: list[list[list[float]]] = Field(description='Argmax/one-hot adjacency after diagonal removal; not the final graph')
    discrete_features: list[list[int]]
    final_to_raw: list[int]
    latent: list[float] = Field(description='Actual 169-element latent vector supplied to generator')
    atom_labels: list[str]
    bond_labels: list[str]

class HistogramBin(BaseModel):
    bin: str
    count: int
    lower: float | None = None
    upper: float | None = None

class PropertyHistogram(BaseModel):
    histogram: list[HistogramBin]
    available: int
    missing: int

class ScatterPoint(BaseModel):
    qed: float
    logp: float
    id: int

class AnalyticsResponse(BaseModel):
    population: str
    counts: dict[str,int]
    rates: dict[str,float | None]
    properties: dict[str,PropertyHistogram]
    atom_counts: list[HistogramBin]
    bond_types: list[HistogramBin]
    scatter: list[ScatterPoint]
    definitions: dict[str,str]

class HistoryPoint(BaseModel):
    x: float
    value: float

class HistorySeries(BaseModel):
    metric: str
    axis: str
    points: list[HistoryPoint]

class HistoryResponse(BaseModel):
    available: bool
    source: str
    message: str
    series: list[HistorySeries]
    checkpoint_marker: None = None
