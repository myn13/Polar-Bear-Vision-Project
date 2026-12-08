'''
Original code that we modified to create src/core/learned_attention.py
Source: https://medium.com/biased-algorithms/temporal-attention-for-video-understanding-ca6fa7c09409
'''
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# Assume we have pre-extracted features for each frame of the video
# video_features: a tensor of shape [batch_size, num_frames, feature_dim]
video_features = torch.randn(32, 50, 512)  # Example tensor for batch_size=32, 50 frames, 512-dim features

class TemporalAttention(nn.Module):
    def __init__(self, feature_dim):
        super(TemporalAttention, self).__init__()
        self.query = nn.Linear(feature_dim, feature_dim)
        self.key = nn.Linear(feature_dim, feature_dim)
        self.value = nn.Linear(feature_dim, feature_dim)
        self.scale = torch.sqrt(torch.FloatTensor([feature_dim]))

    def forward(self, video_features):
        # Compute query, key, and value matrices
        Q = self.query(video_features)  # [batch_size, num_frames, feature_dim]
        K = self.key(video_features)    # [batch_size, num_frames, feature_dim]
        V = self.value(video_features)  # [batch_size, num_frames, feature_dim]

        # Compute attention scores
        attention_scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale  # [batch_size, num_frames, num_frames]
        attention_weights = F.softmax(attention_scores, dim=-1)  # [batch_size, num_frames, num_frames]

        # Apply the attention weights to the value matrix
        attended_features = torch.bmm(attention_weights, V)  # [batch_size, num_frames, feature_dim]

        return attended_features, attention_weights

class VideoClassificationModel(nn.Module):
    def __init__(self, feature_dim, num_classes):
        super(VideoClassificationModel, self).__init__()
        self.temporal_attention = TemporalAttention(feature_dim)
        self.fc = nn.Linear(feature_dim, num_classes)  # Final classification layer

    def forward(self, video_features):
        # Apply temporal attention
        attended_features, attention_weights = self.temporal_attention(video_features)

        # Average the attended features across frames
        video_representation = attended_features.mean(dim=1)  # [batch_size, feature_dim]

        # Classification
        output = self.fc(video_representation)  # [batch_size, num_classes]

        return output, attention_weights

# Assuming you have your video features and labels ready
video_features = torch.randn(32, 50, 512)  # Example batch of 32 videos, 50 frames, 512-dim features
labels = torch.randint(0, 10, (32,))  # Example labels for 10 classes

# Initialize model, loss function, and optimizer
model = VideoClassificationModel(feature_dim=512, num_classes=10)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Training loop
for epoch in range(10):  # Example for 10 epochs
    optimizer.zero_grad()
    
    # Forward pass
    outputs, attention_weights = model(video_features)
    loss = criterion(outputs, labels)
    
    # Backward pass and optimization
    loss.backward()
    optimizer.step()

    print(f'Epoch [{epoch+1}/10], Loss: {loss.item():.4f}')