from dataclasses import dataclass
from typing import List

@dataclass
class DataCfg:
    url: str
    out_dir: str
    filename: str
    min_freq: int
    unk_token: str

@dataclass
class TokCfg:
    spacy_model: str

@dataclass
class TrainCfg:
    chunk_length: int
    batch_size: int
    lr: float
    n_steps: int
    eval_interval: int
    label_smoothing: float
    seed: int
    num_workers: int

@dataclass
class ModelCfg:
    N: int
    d_model: int
    d_ff: int
    h: int
    dropout: float
    max_len: int

@dataclass
class InferenceCfg:
    temperature: float
    eval_start_tokens: List[str]
    gen_tokens: int

@dataclass
class IOCfg:
    ckpt_dir: str
    last_ckpt: str

@dataclass
class Config:
    data: DataCfg
    tokenization: TokCfg
    training: TrainCfg
    model: ModelCfg
    inference: InferenceCfg
    io: IOCfg

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        """
        Construct config from a dict (returned by yaml.safe_load)
        """
        data = d.get("data", {})
        tokenization = d.get("tokenization", {})
        training = d.get("training", {})
        model = d.get("model", {})
        inference = d.get("inference", {})
        io = d.get("io", {})

        return cls(
            data=DataCfg(
                url=data.get("url", ""),
                out_dir=data.get("out_dir", "data/raw"),
                filename=data.get("filename", "text_files/lotr.txt"),
                min_freq=int(data.get("min_freq", 1)),
                unk_token=data.get("unk_token", "<UNK>"),
            ),
            tokenization=TokCfg(spacy_model=tokenization.get("spacy_model", "en_core_web_sm")),
            training=TrainCfg(
                chunk_length=int(training.get("chunk_length", 128)),
                batch_size=int(training.get("batch_size", 64)),
                lr=float(training.get("lr", 0.0005)),
                n_steps=int(training.get("n_steps", 5000)),
                eval_interval=int(training.get("eval_interval", 1000)),
                label_smoothing=float(training.get("label_smoothing", 0.1)),
                seed=int(training.get("seed", 1337)),
                num_workers=int(training.get("num_workers", 2)),
            ),
            model=ModelCfg(
                N=int(model.get("N", 2)),
                d_model=int(model.get("d_model", 256)),
                d_ff=int(model.get("d_ff", 512)),
                h=int(model.get("h", 8)),
                dropout=float(model.get("dropout", 0.1)),
                max_len=int(model.get("max_len", 5000)),
            ),
            inference=InferenceCfg(
                temperature=float(inference.get("temperature", 0.8)),
                eval_start_tokens=inference.get("eval_start_tokens", ["The", "Where", "fight", "Gandalf"]),
                gen_tokens=int(inference.get("gen_tokens", 128)),
            ),
            io=IOCfg(
                ckpt_dir=io.get("ckpt_dir", "outputs"),
                last_ckpt=io.get("last_ckpt", "outputs/last.ckpt"),
            ),
        )
