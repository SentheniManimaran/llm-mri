import torch, warnings; warnings.filterwarnings("ignore")
from transformers import Gemma2Config, Gemma2ForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers

def make_toy(seed=0, layers=4):
    words=["<pad>","<eos>","<bos>","<unk>"]+"the cat sat on mat dog a paris france capital of is . , i you he rome italy tokyo japan".split()
    tk=Tokenizer(models.WordLevel({w:i for i,w in enumerate(words)},unk_token="<unk>")); tk.pre_tokenizer=pre_tokenizers.Whitespace()
    from tokenizers.processors import TemplateProcessing
    tk.post_processor=TemplateProcessing(single="<bos> $A",special_tokens=[("<bos>",2)])
    tok=PreTrainedTokenizerFast(tokenizer_object=tk,pad_token="<pad>",eos_token="<eos>",bos_token="<bos>",unk_token="<unk>")
    tok.chat_template="{% for m in messages %}user {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}"
    cfg=Gemma2Config(vocab_size=len(words),hidden_size=64,intermediate_size=128,num_hidden_layers=layers,num_attention_heads=4,num_key_value_heads=2,head_dim=16,sliding_window=6,max_position_embeddings=64,query_pre_attn_scalar=16,final_logit_softcapping=30.0,attn_logit_softcapping=50.0,pad_token_id=0,eos_token_id=1,bos_token_id=2)
    torch.manual_seed(seed); hf=Gemma2ForCausalLM(cfg).eval()
    from transformer_lens import TransformerBridge
    return TransformerBridge.boot_transformers("google/gemma-2-9b",hf_model=hf,tokenizer=tok,device="cpu"), hf, tok


def make_toy_sae(d_in, d_sae=256, seed=1, threshold=0.5):
    """A random JumpReLU SAE (SAELens class) with unit-norm decoder rows, for smoke tests."""
    from sae_lens import JumpReLUSAE, JumpReLUSAEConfig
    cache = {}

    def load(layer):
        if layer not in cache:
            torch.manual_seed(seed + layer)
            s = JumpReLUSAE(JumpReLUSAEConfig(d_in=d_in, d_sae=d_sae))
            with torch.no_grad():
                s.W_enc.copy_(torch.randn(d_in, d_sae) / d_in ** 0.5)
                s.W_dec.copy_(torch.nn.functional.normalize(torch.randn(d_sae, d_in), dim=1))
                s.b_enc.zero_(); s.b_dec.zero_()
                s.threshold.fill_(threshold)
            cache[layer] = s
        return cache[layer]
    return load


def make_toy_qwen(seed=0, layers=8):
    """Tiny random Qwen3.5-shaped model (3 linear-attention layers, then 1 full-attention layer, repeating)."""
    words = ["<pad>", "<|endoftext|>", "<|im_end|>", "<unk>"] + "the cat sat on mat dog a paris france capital of is . , i you he rome italy tokyo japan user assistant".split()
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>")); tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<|im_end|>", unk_token="<unk>")
    tok.chat_template = "{% for m in messages %}user {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}"
    from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM
    cfg = Qwen3_5TextConfig(vocab_size=len(words), hidden_size=64, intermediate_size=128, num_hidden_layers=layers, num_attention_heads=4,
                            num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
                            linear_value_head_dim=16, linear_conv_kernel_dim=4, max_position_embeddings=128, tie_word_embeddings=False,
                            pad_token_id=0, eos_token_id=2)
    torch.manual_seed(seed); hf = Qwen3_5ForCausalLM(cfg).eval()
    from transformer_lens import TransformerBridge
    return TransformerBridge.boot_transformers("Qwen/Qwen3.5-9B", hf_model=hf, tokenizer=tok, device="cpu"), hf, tok
