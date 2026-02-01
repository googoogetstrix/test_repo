from llm_sdk import Small_LLM_Model
import json
import argparse
from pathlib import Path
import numpy as np
import math
from pydantic import BaseModel, PrivateAttr
from typing import Dict


class CallMeMaybe_LLM_Model(BaseModel):

    _llm: Small_LLM_Model = PrivateAttr(None)
    _vocab: str = PrivateAttr(None) 
    _max_tokens_limit: int = 256
    _token_to_id: Dict[str, int] = PrivateAttr([])
    _id_to_token: Dict[int, str] = PrivateAttr([])
    EOT_TOKEN_ID: int = 16141

    def __post_init_post_parse__(self):

        print(" ___POST_INIT__")

        USE_LOCAL = True
        if USE_LOCAL:
            self._vocab = '../data/_delme.json'
        else:
            self._llm = Small_LLM_Model()
            self._vocab = self._llm.get_path_to_vocabulary_json()
        with open(self._vocab, "r") as f:
            self._token_to_id = json.load(f)
        self._id_to_token = {v: k for k, v in self._token_to_id.items()}

    def encode(self, text: str) -> list[int]:
        tokens = []
        i = 0
        while i < len(text):
            # Try to find longest token match
            for j in range(len(text), i, -1):
                piece = text[i:j]
                if piece in self._token_to_id:
                    tokens.append(self._token_to_id[piece])
                    i = j
                    break
            else:
                # unknown token: fallback
                tokens.append(self._token_to_id.get("<|unk|>", 0))
                i += 1
        return tokens

    def decode(self, ids: list[int]) -> str:
        return "".join(self._id_to_token[i] for i in ids)
