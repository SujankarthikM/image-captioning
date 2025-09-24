import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from transformers import AutoTokenizer
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os
import io
import base64

# --- 1. INSTALL REQUIRED LIBRARIES ---
# pip install flask torch torchvision transformers shap scikit-image matplotlib
from flask import Flask, request, jsonify, render_template, Response
import json

# --- 2. MODEL DEFINITIONS (Corrected __init__) ---
class ResNetEncoder(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()
        resnet = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
        self.conv1, self.bn1, self.relu, self.maxpool = resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool
        self.layer1, self.layer2, self.layer3, self.layer4 = resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        for p in self.parameters():
            p.requires_grad = False
        self.feature_proj = nn.Linear(2048, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        feats = self.layer4(x)
        b, c, h, w = feats.shape
        feats = feats.permute(0, 2, 3, 1).reshape(b, h * w, c)
        return self.dropout(self.layer_norm(self.feature_proj(feats)))


def resnet101_encoder():
    return ResNetEncoder(d_model=512)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k, self.num_heads = d_model // num_heads, num_heads
        self.w_q, self.w_k, self.w_v, self.w_o = [nn.Linear(d_model, d_model) for _ in range(4)]
        self.dropout = nn.Dropout(dropout)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)
        attn = self.dropout(F.softmax(scores, dim=-1))
        return torch.matmul(attn, V), attn

    def forward(self, query, key, value, mask=None):
        bsz = query.size(0)
        Q = self.w_q(query).view(bsz, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(bsz, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(bsz, -1, self.num_heads, self.d_k).transpose(1, 2)
        out, _ = self.scaled_dot_product_attention(Q, K, V, mask)
        out = out.transpose(1, 2).contiguous().view(bsz, -1, self.num_heads * self.d_k)
        return self.w_o(out)


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.norm1, self.norm2, self.norm3 = [nn.LayerNorm(d_model) for _ in range(3)]
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, self_mask=None, cross_mask=None):
        a = self.self_attention(x, x, x, self_mask)
        x = self.norm1(x + self.dropout(a))
        a = self.cross_attention(x, enc_out, enc_out, cross_mask)
        x = self.norm2(x + self.dropout(a))
        f = self.feed_forward(x)
        return self.norm3(x + self.dropout(f))


class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model=512, num_heads=8, num_layers=6, d_ff=2048, max_seq_length=50, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = self._positional_encoding(max_seq_length, d_model)
        self.layers = nn.ModuleList(
            [TransformerDecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.output_projection = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def _positional_encoding(self, max_len, d_model):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(position * div_term), torch.cos(position * div_term)
        return pe.unsqueeze(0)

    def _causal_mask(self, seq_len):
        return torch.triu(torch.ones(seq_len, seq_len), diagonal=1) == 0

    def forward(self, encoder_output, captions):
        bsz, seq_len = captions.size()
        x = self.embedding(captions) * math.sqrt(self.d_model)
        x = self.dropout(x + self.pos_encoding[:, :seq_len, :].to(x.device))
        mask = self._causal_mask(seq_len).to(x.device)
        for layer in self.layers:
            x = layer(x, encoder_output, mask)
        return self.output_projection(x)


class ImageCaptioningModel(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder

    def forward(self, images, captions):
        return self.decoder(self.encoder(images), captions)


# --- [HELPER FUNCTIONS] ---
def build_model(
    encoder_fn,
    decoder_cls,
    tokenizer_name="bert-base-uncased",
    d_model=512,
    num_heads=8,
    num_layers=6,
    d_ff=2048,
    dropout=0.1,
    device="cpu",
):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model = ImageCaptioningModel(
        encoder_fn().to(device),
        decoder_cls(
            vocab_size=tokenizer.vocab_size,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            dropout=dropout,
        ).to(device),
    )
    return model, tokenizer


def generate_caption(model, tokenizer, image, device, max_length=50):
    image_transforms = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    model.eval()
    image_tensor = image_transforms(image).unsqueeze(0).to(device)
    start_token, end_token = tokenizer.cls_token_id, tokenizer.sep_token_id
    caption_ids = torch.tensor([start_token], device=device).unsqueeze(0)
    with torch.no_grad():
        encoder_output = model.encoder(image_tensor)
        for _ in range(max_length):
            predictions = model.decoder(encoder_output, caption_ids)[:, -1, :]
            predicted_id = torch.argmax(predictions, dim=-1)
            caption_ids = torch.cat([caption_ids, predicted_id.unsqueeze(0)], dim=1)
            if predicted_id.item() == end_token:
                break
    return tokenizer.decode(caption_ids.squeeze(0), skip_special_tokens=True)


# --- [SHAP WRAPPER] ---
class ImagePredictionWrapper:
    def __init__(self, model, tokenizer, preceding_tokens, target_token_id, device):
        self.model, self.tokenizer = model, tokenizer
        self.preceding_tokens = preceding_tokens.to(device)
        self.target_token_id = target_token_id
        self.device = device
        self.transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __call__(self, numpy_images):
        self.model.eval()
        with torch.no_grad():
            images_tensor = torch.stack([self.transform(img) for img in numpy_images]).to(self.device)
            encoder_output = self.model.encoder(images_tensor)
            text_input = self.preceding_tokens.repeat(images_tensor.size(0), 1)
            predictions = self.model.decoder(encoder_output, text_input)
            last_token_logits = predictions[:, -1, :]
            last_token_probs = F.softmax(last_token_logits, dim=-1)
            target_token_probs = last_token_probs[:, self.target_token_id]
            return target_token_probs.cpu().numpy().tolist()


# --- [FLASK APP SETUP] ---
app = Flask(__name__)

# --- Load Model and Tokenizer (Global) ---
print("Loading model and tokenizer...")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
try:
    MODEL, TOKENIZER = build_model(ResNetEncoder, TransformerDecoder, device=DEVICE)
    CKPT_PATH = r"D:\dclv\test\model.pth"
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(f"Model checkpoint not found at {CKPT_PATH}. Please update the path.")
    STATE_DICT = torch.load(CKPT_PATH, map_location=DEVICE)
    MODEL.load_state_dict(STATE_DICT)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    MODEL, TOKENIZER = None, None


# --- Define Routes ---
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if not MODEL or not TOKENIZER:
        return Response(json.dumps({"error": "Model not loaded"}), status=500, mimetype="application/json")
    if "file" not in request.files:
        return Response(json.dumps({"error": "No file part"}), status=400, mimetype="application/json")

    file = request.files["file"]
    if file.filename == "":
        return Response(json.dumps({"error": "No selected file"}), status=400, mimetype="application/json")

    def generate_explanations():
        try:
            image = Image.open(file.stream).convert("RGB")

            # 1. Yield Caption Immediately
            caption = generate_caption(MODEL, TOKENIZER, image.copy(), DEVICE)
            yield f"event: caption\ndata: {json.dumps({'caption': caption})}\n\n"

            # 2. Prepare for SHAP
            token_ids = TOKENIZER.encode(caption, add_special_tokens=False)
            words_for_display = caption.split()
            image_for_shap = image.copy().resize((224, 224))
            image_np = np.array(image_for_shap)

            # 3. Loop and Yield SHAP Explanations
            for i in range(len(token_ids)):
                target_word = words_for_display[i] if i < len(words_for_display) else ""
                target_token_id = token_ids[i]

                preceding_tokens = [TOKENIZER.cls_token_id] + token_ids[:i]
                preceding_tokens_tensor = torch.tensor([preceding_tokens])

                wrapper = ImagePredictionWrapper(MODEL, TOKENIZER, preceding_tokens_tensor, target_token_id, DEVICE)
                masker = shap.maskers.Image("blur(128,128)", image_np.shape)
                explainer = shap.Explainer(wrapper, masker)

                shap_values = explainer(image_np[np.newaxis, ...], max_evals=200, batch_size=50)

                fig, ax = plt.subplots(figsize=(6, 6))
                shap.image_plot(shap_values, show=False, ax=ax)
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight")
                plt.close(fig)
                img_str = base64.b64encode(buf.getvalue()).decode("utf-8")

                yield f"event: explanation\ndata: {json.dumps({'word': target_word, 'image_b64': img_str})}\n\n"

            yield "event: end\ndata: {}\n\n"

        except Exception as e:
            yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"

    return Response(generate_explanations(), mimetype="text/event-stream")


if __name__ == "__main__":
    app.run(debug=True, threaded=False)
