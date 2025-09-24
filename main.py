import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from transformers import AutoTokenizer
from PIL import Image
import os

# Flask for web server
from flask import Flask, request, jsonify, render_template

# --- [PASTE ALL YOUR MODEL CLASSES HERE] ---
# ResNetEncoder, MultiHeadAttention, TransformerDecoderLayer, 
# TransformerDecoder, ImageCaptioningModel...
class ResNetEncoder(nn.Module):
    def __init__(self, d_model=512):
        super().__init__()
        resnet = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        for p in self.parameters():
            p.requires_grad = False
        self.feature_proj = nn.Linear(2048, d_model)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        feats = self.layer4(x)
        b, c, h, w = feats.shape
        feats = feats.permute(0, 2, 3, 1).reshape(b, h * w, c)
        proj = self.feature_proj(feats)
        return self.dropout(self.layer_norm(proj))

def resnet101_encoder():
    return ResNetEncoder(d_model=512)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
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
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, self_mask=None, cross_mask=None):
        a = self.self_attention(x, x, x, self_mask)
        x = self.norm1(x + self.dropout(a))
        a = self.cross_attention(x, enc_out, enc_out, cross_mask)
        x = self.norm2(x + self.dropout(a))
        f = self.feed_forward(x)
        return self.norm3(x + self.dropout(f))

class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model=512, num_heads=8, num_layers=6,
                 d_ff=2048, max_seq_length=50, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = self._positional_encoding(max_seq_length, d_model)
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        self.output_projection = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def _positional_encoding(self, max_len, d_model):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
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
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, images, captions):
        enc = self.encoder(images)
        return self.decoder(enc, captions)


# --- [HELPER FUNCTIONS] ---
def build_model(encoder_fn, decoder_cls, tokenizer_name='bert-base-uncased',
                d_model=512, num_heads=8, num_layers=6,
                d_ff=2048, dropout=0.1, device='cpu'):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    vocab_size = tokenizer.vocab_size
    encoder = encoder_fn().to(device)
    decoder = decoder_cls(vocab_size=vocab_size, d_model=d_model,
                          num_heads=num_heads, num_layers=num_layers,
                          d_ff=d_ff, dropout=dropout).to(device)
    model = ImageCaptioningModel(encoder, decoder).to(device)
    return model, tokenizer

def generate_caption(model, tokenizer, image, device, max_length=50):
    # This function now takes an image object instead of a path
    image_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    model.eval()
    
    image = image_transforms(image).unsqueeze(0).to(device)

    start_token = tokenizer.cls_token_id
    end_token = tokenizer.sep_token_id

    caption_ids = torch.tensor([start_token], device=device).unsqueeze(0)

    with torch.no_grad():
        encoder_output = model.encoder(image)
        for _ in range(max_length):
            decoder_output = model.decoder(encoder_output, caption_ids)
            predictions = decoder_output[:, -1, :]
            predicted_id = torch.argmax(predictions, dim=-1)
            
            caption_ids = torch.cat([caption_ids, predicted_id.unsqueeze(0)], dim=1)

            if predicted_id.item() == end_token:
                break
    
    caption = tokenizer.decode(caption_ids.squeeze(0), skip_special_tokens=True)
    return caption


# --- [FLASK APP SETUP] ---
app = Flask(__name__)

# --- Load Model and Tokenizer ---
print("Loading model and tokenizer...")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL, TOKENIZER = build_model(resnet101_encoder, TransformerDecoder, device=DEVICE)
CKPT_PATH = r"D:\dclv\test\model.pth" # Make sure this path is correct
STATE_DICT = torch.load(CKPT_PATH, map_location=DEVICE)
MODEL.load_state_dict(STATE_DICT)
print("Model loaded successfully.")

# --- Define Routes ---
@app.route('/', methods=['GET'])
def index():
    # Render the main HTML page
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file:
        try:
            # Open the image file from the request
            image = Image.open(file.stream).convert("RGB")
            
            # Generate the caption
            caption = generate_caption(MODEL, TOKENIZER, image, DEVICE)
            
            # Return the caption as JSON
            return jsonify({'caption': caption})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)