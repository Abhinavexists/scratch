from typing import Any, cast

import torch

from attention_is_all_you_need.src.model.parameter import (
    init_decoder_layer_parameters,
    init_embedding_and_projection_parameters,
    init_encoder_layer_parameters,
)


def make_model_params(tie_weights=True):
    torch.manual_seed(7)
    params = cast(
        dict[str, Any],
        init_embedding_and_projection_parameters(9, 4, tie_weights),
    )
    params["encoder_layers"] = [
        init_encoder_layer_parameters(4, 2, 8) for _ in range(2)
    ]
    params["decoder_layers"] = [
        init_decoder_layer_parameters(4, 2, 8) for _ in range(2)
    ]
    return params
