from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Dict, List


@dataclass
class Vocabulary:
    encoder: List[str]
    decoder: List[str]
    _encoder_map: Dict[str, int] = field(init=False, repr=False)
    _decoder_map: Dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._encoder_map = {token: idx for idx, token in enumerate(self.encoder)}
        self._decoder_map = {token: idx for idx, token in enumerate(self.decoder)}

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Vocabulary":
        if path is None:
            with resources.files("hama.assets").joinpath("g2p_vocab.json").open("r", encoding="utf-8") as rf:
                data = json.load(rf)
        else:
            with open(path, "r", encoding="utf-8") as rf:
                data = json.load(rf)
        return cls(encoder=data["encoder"], decoder=data["decoder"])

    @property
    def encoder_token_to_id(self) -> Dict[str, int]:
        return self._encoder_map

    @property
    def decoder_token_to_id(self) -> Dict[str, int]:
        return self._decoder_map

    @property
    def pad_id(self) -> int:
        return self._decoder_map["<pad>"]

    @property
    def sos_id(self) -> int:
        return self._decoder_map["<sos>"]

    @property
    def eos_id(self) -> int:
        return self._decoder_map["<eos>"]
