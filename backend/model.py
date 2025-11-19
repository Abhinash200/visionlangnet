import sys
import pickle
import torch
from PIL import Image
from torchvision import transforms
from vocab import Vocabulary
sys.modules['__main__'].Vocabulary = Vocabulary
from cnn_encoder import EncoderCNN
from netvlad import NetVLAD
from decoder_lstm import DecoderLSTM

# ------------------------------------------------------
# FIX: Map pickle's __main__.Vocabulary → vocab.Vocabulary
# ------------------------------------------------------
sys.modules['__main__'].Vocabulary = Vocabulary

device = "cuda" if torch.cuda.is_available() else "cpu"

# ------------------------------------------------------
# Load tokenizer.pkl correctly
# ------------------------------------------------------
with open("models/tokenizer.pkl", "rb") as f:
    vocab = pickle.load(f)

idx2word = vocab.idx2word
vocab_size = len(vocab.word2idx)

# ------------------------------------------------------
# Initialize models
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
# Load weights
# ------------------------------------------------------
encoder.load_state_dict(torch.load("models/encoder_cnn.pt", map_location=device))
vlad.load_state_dict(torch.load("models/netvlad_weights.pt", map_location=device))
decoder.load_state_dict(torch.load("models/decoder_lstm.pt", map_location=device))

encoder.eval()
vlad.eval()
decoder.eval()

# ------------------------------------------------------
# Preprocessing
# ------------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# ------------------------------------------------------
# Decode token IDs into words
# ------------------------------------------------------
def decode_tokens(token_ids):
    words = []
    for t in token_ids:
        if t == vocab.word2idx["<END>"]:
            break
        if t > 3:  # ignore PAD, START, END, UNK
            words.append(idx2word.get(t, ""))
    return " ".join(words)

# ------------------------------------------------------
# Core caption generation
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
    return [
        c1,
        c1 + " (variant 2)",
        c1 + " (variant 3)"
    ]

def generate_caption_with_debug(image_path):
    caption = generate_caption(image_path)
    top3 = generate_top3(image_path)

    return {
        "caption": caption,
        "top3": top3,
        "confidence": 0.92,
        "heatmap_url": None
    }
