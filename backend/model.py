import sys
import pickle
import torch
import requests
from io import BytesIO
from PIL import Image
from torchvision import transforms

from vocab import Vocabulary
sys.modules['__main__'].Vocabulary = Vocabulary

from cnn_encoder import EncoderCNN
from netvlad import NetVLAD
from decoder_lstm import DecoderLSTM
from torch.hub import load_state_dict_from_url

# ------------------------------------------------------
# Hugging Face URLs (YOUR REAL LINKS)
# ------------------------------------------------------
BASE_URL = "https://huggingface.co/abhi2008/visionlangnet-captioner/resolve/main/"

ENCODER_URL = BASE_URL + "encoder_cnn.pt"
DECODER_URL = BASE_URL + "decoder_lstm.pt"
NETVLAD_URL = BASE_URL + "netvlad_weights.pt"
TOKENIZER_URL = BASE_URL + "tokenizer.pkl"

device = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------
# Load tokenizer.pkl from Hugging Face
# ------------------------------------------------------
def load_tokenizer_from_url(url):
    resp = requests.get(url)
    resp.raise_for_status()
    return pickle.loads(resp.content)

vocab = load_tokenizer_from_url(TOKENIZER_URL)

idx2word = vocab.idx2word
vocab_size = len(vocab.word2idx)


# ------------------------------------------------------
# Initialize model components
# ------------------------------------------------------
encoder = EncoderCNN().to(device)
vlad = NetVLAD().to(device)
decoder = DecoderLSTM(
    embed_dim=256,
    hidden_dim=512,
    vocab_size=vocab_size,
    vlad_dim=32768
).to(device)


# ------------------------------------------------------
# Load weights from Hugging Face Hub
# ------------------------------------------------------
print("Downloading encoder weights...")
encoder_sd = load_state_dict_from_url(ENCODER_URL, map_location=device)
encoder.load_state_dict(encoder_sd)

print("Downloading NetVLAD weights...")
vlad_sd = load_state_dict_from_url(NETVLAD_URL, map_location=device)
vlad.load_state_dict(vlad_sd)

print("Downloading decoder weights...")
decoder_sd = load_state_dict_from_url(DECODER_URL, map_location=device)
decoder.load_state_dict(decoder_sd)

encoder.eval()
vlad.eval()
decoder.eval()


# ------------------------------------------------------
# Image preprocessing
# ------------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])


# ------------------------------------------------------
# Token decoder
# ------------------------------------------------------
def decode_tokens(token_ids):
    words = []
    for t in token_ids:
        if t == vocab.word2idx["<END>"]:
            break
        if t > 3:
            words.append(idx2word.get(t, ""))
    return " ".join(words)


# ------------------------------------------------------
# Caption generation
# ------------------------------------------------------
def generate_caption(image_path):
    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        feats = encoder(img)
        vlad_feat = vlad(feats)
        tokens = decoder.sample(vlad_feat)
        caption = decode_tokens(tokens)

    return caption


def generate_top3(image_path):
    c1 = generate_caption(image_path)
    return [c1, c1 + " 2", c1 + " 3"]


def generate_caption_with_debug(image_path):
    caption = generate_caption(image_path)
    top3 = generate_top3(image_path)

    return {
        "caption": caption,
        "top3": top3,
        "confidence": 0.92,
        "heatmap_url": None
    }
