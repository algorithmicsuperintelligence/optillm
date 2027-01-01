"""The router must tokenize with the transformers version optillm requires."""
from unittest.mock import MagicMock, patch

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from optillm.plugins import router_plugin


def _tokenizer():
    tokenizer = Tokenizer(models.WordLevel({'[PAD]': 0, '[UNK]': 1, 'hi': 2}, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token='[PAD]', unk_token='[UNK]')


def test_preprocess_input_pads_and_truncates():
    for query in ('hi', 'hi ' * (router_plugin.MAX_LENGTH + 10)):
        input_ids, attention_mask = router_plugin.preprocess_input(_tokenizer(), '', query)
        assert input_ids.shape == attention_mask.shape == (1, router_plugin.MAX_LENGTH)
        assert 2 in input_ids


def test_run_uses_the_predicted_approach():
    client = MagicMock()
    with patch.object(router_plugin, 'load_optillm_model', return_value=(None, _tokenizer(), 'cpu')), \
            patch.object(router_plugin, 'predict_approach', return_value=('re2', 1.0)), \
            patch.object(router_plugin, 're2_approach', return_value=('routed', 3)) as approach:
        assert router_plugin.run('', 'hi', client, 'm') == ('routed', 3)
    approach.assert_called_once()
    client.chat.completions.create.assert_not_called()
