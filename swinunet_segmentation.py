import os
import datetime
import numpy as np
import nibabel as nib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from scipy.ndimage import rotate, center_of_mass, label
from skimage import exposure, measure, morphology

# Disable MKL to avoid compatibility issues
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_DISABLE_MKL'] = '1'

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv2D, MaxPooling2D, Dropout, UpSampling2D, 
                                      concatenate, Activation, BatchNormalization, 
                                      Conv2DTranspose, Dense, Reshape, LayerNormalization,
                                      MultiHeadAttention, Add, GlobalAveragePooling2D, Layer)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, CSVLogger, Callback, ReduceLROnPlateau
import cv2
from tqdm import tqdm
import gc
import psutil
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils.dataframe import dataframe_to_rows

print("=" * 80)
print("Swin-UNet Brain Tumor Segmentation System")
print("=" * 80)
print(f"TensorFlow Version: {tf.__version__}")
print(f"GPU Available: {len(tf.config.list_physical_devices('GPU'))} GPU(s)")
if tf.config.list_physical_devices('GPU'):
    for gpu in tf.config.list_physical_devices('GPU'):
        print(f"  - {gpu}")
print("=" * 80)

# Configuration
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
USER_DATASET_DIR = os.environ.get('BRATS_DATA_DIR', os.path.join(ROOT_DIR, "BraTS2020_TrainingData", "MICCAI_BraTS2020_TrainingData"))
RESULTS_PATH = os.path.join(ROOT_DIR, "results")
SEGMENTED_IMAGES_PATH = os.path.join(RESULTS_PATH, "segmented_images", "swinunet")
METRICS_PATH = os.path.join(RESULTS_PATH, "metrics")

EPOCH_DATA_PATH = os.path.join(METRICS_PATH, "epoch_data")
TRAIN_DATA_PATH = os.path.join(METRICS_PATH, "train_data")
TEST_DATA_PATH = os.path.join(METRICS_PATH, "test_data")

os.makedirs(SEGMENTED_IMAGES_PATH, exist_ok=True)
os.makedirs(METRICS_PATH, exist_ok=True)
os.makedirs(EPOCH_DATA_PATH, exist_ok=True)
os.makedirs(TRAIN_DATA_PATH, exist_ok=True)
os.makedirs(TEST_DATA_PATH, exist_ok=True)

# Swin-UNet Configuration - Optimized for better performance
SWINUNET_CONFIG = {
    'img_size': 240,
    'patch_size': 4,       # Swin Transformer uses 4x4 patches
    'in_channels': 2,
    'num_classes': 1,
    'embed_dim': 96,       # C in Swin Transformer paper
    'depths': [2, 2, 6, 2],  # Number of Swin Transformer blocks at each stage
    'num_heads': [3, 6, 12, 24],  # Number of attention heads at each stage
    'window_size': 7,      # Window size for Swin attention (7x7)
    'mlp_ratio': 4,
    'dropout_rate': 0.1,
    'attn_dropout_rate': 0.1,
    'drop_path_rate': 0.2, # Stochastic depth rate
}

# Training Configuration - Improved
MEMORY_CONFIG = {
    'max_patients': 369,      # Use all patients
    'train_patients': 369,    # Use all patients for training
    'batch_size': 2,
    'max_slices_per_patient': 10,  # Increased from 5 for more training data
    'max_slices_evaluation': 10,   # Increased from 5
    'training_batch_size': 2,
    'prediction_batch_size': 2,
    'max_epochs': 100,        # Increased from 30 for better convergence
}

# Data Augmentation Configuration
AUGMENTATION_CONFIG = {
    'enabled': True,
    'rotation_range': 15,      # ±15 degrees
    'flip_horizontal': True,
    'flip_vertical': True,
    'brightness_range': 0.2,   # ±20%
    'contrast_range': 0.2,     # ±20%
    'zoom_range': 0.1,         # ±10%
}

# Loss Function Configuration
LOSS_CONFIG = {
    'focal_loss_alpha': 0.25,
    'focal_loss_gamma': 2.0,
    'dice_weight': 1.0,
    'focal_weight': 1.0,
    'class_weight_tumor': 2.0,  # Weight tumor class higher
}

# Inference Configuration
INFERENCE_CONFIG = {
    'use_tta': True,           # Test-time augmentation for better predictions
    'tta_augmentations': 4,    # Number of augmentations (1=none, 2=h_flip, 3=+v_flip, 4=+both)
    'post_process': True,      # Apply morphological post-processing
    'min_tumor_size': 50,      # Minimum tumor size in pixels
}

# Modality configuration: run separate experiments for each modality
MODALITY_CONFIG = {
    'run_separate_modalities': True,
    'modalities': ['t1ce', 'flair', 'combined'],
}


def get_result_prefix(modality='combined'):
    """Return filename prefix for a given modality run."""
    if modality == 'combined':
        return 'swinunet'
    return f"swinunet_{modality}"

# Training Optimization
TRAINING_OPTIMIZATION = {
    'mixed_precision': True,   # Use mixed precision for faster training (requires GPU)
    'xla_compilation': False,  # XLA compilation (may improve performance on some GPUs)
}

# Enable mixed precision training for faster training and lower memory usage
if TRAINING_OPTIMIZATION['mixed_precision']:
    try:
        from tensorflow.keras import mixed_precision
        mixed_precision.set_global_policy('mixed_float16')
        print("[OK] Mixed precision training enabled (FP16)")
    except Exception as e:
        print(f"[WARNING] Could not enable mixed precision: {e}")

# ============================================================================
# Utility Functions
# ============================================================================

def get_memory_usage():
    """Get current memory usage in MB"""
    try:
        process = psutil.Process(os.getpid())
        memory_mb = process.memory_info().rss / 1024 / 1024
        return memory_mb
    except:
        return "Unknown"

def find_data_path():
    """Auto-detect BraTS data directory"""
    if USER_DATASET_DIR and os.path.isdir(USER_DATASET_DIR):
        # Check if BraTS patient folders exist directly in USER_DATASET_DIR
        try:
            contents = os.listdir(USER_DATASET_DIR)
            # If we find BraTS patient folders directly, use this path
            if any(d.startswith('BraTS') for d in contents):
                print(f"Using dataset path: {USER_DATASET_DIR}")
                return USER_DATASET_DIR
        except Exception:
            pass
        
        # Otherwise check for nested MICCAI_BraTS2020_TrainingData
        mic_dir = os.path.join(USER_DATASET_DIR, "MICCAI_BraTS2020_TrainingData")
        if os.path.isdir(mic_dir):
            print(f"Using dataset path: {mic_dir}")
            return mic_dir
        
        print(f"Using dataset path: {USER_DATASET_DIR}")
        return USER_DATASET_DIR
    
    parent_dir = os.path.dirname(ROOT_DIR)
    grandparent_dir = os.path.dirname(parent_dir)
    candidates = [
        os.path.join(ROOT_DIR, "BraTS2020_TrainingData"),
        os.path.join(ROOT_DIR, "BraTS2020_TrainingData", "MICCAI_BraTS2020_TrainingData"),
        os.path.join(ROOT_DIR, "archive", "BraTS2020_TrainingData"),
        os.path.join(parent_dir, "BraTS2020_TrainingData"),
        os.path.join(parent_dir, "BraTS2020_TrainingData", "MICCAI_BraTS2020_TrainingData"),
        os.path.join(parent_dir, "archive", "BraTS2020_TrainingData"),
        os.path.join(grandparent_dir, "BraTS2020_TrainingData"),
        os.path.join(grandparent_dir, "BraTS2020_TrainingData", "MICCAI_BraTS2020_TrainingData"),
    ]
    for path in candidates:
        if os.path.isdir(path):
            print(f"Using training data path: {path}")
            return path
    searched = "\n".join(candidates)
    raise FileNotFoundError(
        "Could not find BraTS training data directory.\n"
        "Set BRATS_DATA_DIR to your dataset root or place the folder in one of these locations:\n"
        f"{searched}"
    )

DATA_PATH = find_data_path()

# ============================================================================
# Swin-UNet Architecture Components
# ============================================================================

class WindowPartition(Layer):
    """
    Partition features into non-overlapping windows
    Args:
        window_size: Window size (M)
    """
    def __init__(self, window_size, **kwargs):
        super(WindowPartition, self).__init__(**kwargs)
        self.window_size = window_size
    
    def call(self, x):
        B = tf.shape(x)[0]
        H = tf.shape(x)[1]
        W = tf.shape(x)[2]
        C = tf.shape(x)[3]
        
        # Reshape to windows
        x = tf.reshape(x, [B, H // self.window_size, self.window_size, 
                          W // self.window_size, self.window_size, C])
        x = tf.transpose(x, [0, 1, 3, 2, 4, 5])
        windows = tf.reshape(x, [-1, self.window_size, self.window_size, C])
        return windows
    
    def get_config(self):
        config = super().get_config()
        config.update({'window_size': self.window_size})
        return config


class WindowReverse(Layer):
    """
    Reverse window partition back to original feature map
    """
    def __init__(self, window_size, **kwargs):
        super(WindowReverse, self).__init__(**kwargs)
        self.window_size = window_size
    
    def call(self, windows, H, W):
        B = tf.shape(windows)[0] // ((H // self.window_size) * (W // self.window_size))
        C = tf.shape(windows)[-1]
        x = tf.reshape(windows, [B, H // self.window_size, W // self.window_size,
                                self.window_size, self.window_size, C])
        x = tf.transpose(x, [0, 1, 3, 2, 4, 5])
        x = tf.reshape(x, [B, H, W, C])
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'window_size': self.window_size
        })
        return config


class WindowAttention(Layer):
    """
    Window-based multi-head self-attention (W-MSA) module
    Args:
        dim: Number of input channels
        window_size: Window size
        num_heads: Number of attention heads
    """
    def __init__(self, dim, window_size, num_heads, dropout_rate=0.1, **kwargs):
        super(WindowAttention, self).__init__(**kwargs)
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.dropout_rate = dropout_rate
        self.scale = (dim // num_heads) ** -0.5
    
    def build(self, input_shape):
        # QKV projection
        self.qkv = Dense(self.dim * 3, use_bias=True)
        self.attn_drop = Dropout(self.dropout_rate)
        self.proj = Dense(self.dim)
        self.proj_drop = Dropout(self.dropout_rate)
        
        # Relative position bias
        self.relative_position_bias_table = self.add_weight(
            name='relative_position_bias',
            shape=((2 * self.window_size - 1) * (2 * self.window_size - 1), self.num_heads),
            initializer='zeros',
            trainable=True
        )
        
        super(WindowAttention, self).build(input_shape)
    
    def call(self, x, mask=None, training=False):
        B_ = tf.shape(x)[0]
        N = tf.shape(x)[1]
        C = tf.shape(x)[2]
        
        # QKV projection
        qkv = self.qkv(x)
        qkv = tf.reshape(qkv, [B_, N, 3, self.num_heads, C // self.num_heads])
        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Scaled dot-product attention
        q = q * self.scale
        attn = tf.matmul(q, k, transpose_b=True)
        
        # Add relative position bias (simplified - using learnable bias per head)
        # In full implementation, this would use proper 2D relative position encoding
        relative_position_bias = tf.reduce_mean(self.relative_position_bias_table, axis=0)
        relative_position_bias = tf.reshape(relative_position_bias, [1, self.num_heads, 1, 1])
        attn = attn + relative_position_bias
        
        # Apply softmax
        attn = tf.nn.softmax(attn, axis=-1)
        attn = self.attn_drop(attn, training=training)
        
        # Aggregate values
        x = tf.matmul(attn, v)
        x = tf.transpose(x, [0, 2, 1, 3])
        x = tf.reshape(x, [B_, N, C])
        
        # Output projection
        x = self.proj(x)
        x = self.proj_drop(x, training=training)
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'dim': self.dim,
            'window_size': self.window_size,
            'num_heads': self.num_heads,
            'dropout_rate': self.dropout_rate
        })
        return config


class SwinTransformerBlock(Layer):
    """
    Swin Transformer Block
    Args:
        dim: Number of input channels
        num_heads: Number of attention heads
        window_size: Window size
        shift_size: Shift size for SW-MSA
        mlp_ratio: Ratio of mlp hidden dim to embedding dim
    """
    def __init__(self, dim, num_heads, window_size=7, shift_size=0, 
                 mlp_ratio=4, dropout_rate=0.1, **kwargs):
        super(SwinTransformerBlock, self).__init__(**kwargs)
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        self.dropout_rate = dropout_rate
    
    def build(self, input_shape):
        self.norm1 = LayerNormalization(epsilon=1e-5)
        self.attn = WindowAttention(
            dim=self.dim,
            window_size=self.window_size,
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate
        )
        self.drop_path = Dropout(self.dropout_rate)
        self.norm2 = LayerNormalization(epsilon=1e-5)
        
        mlp_hidden_dim = int(self.dim * self.mlp_ratio)
        self.mlp = tf.keras.Sequential([
            Dense(mlp_hidden_dim, activation='gelu'),
            Dropout(self.dropout_rate),
            Dense(self.dim),
            Dropout(self.dropout_rate)
        ])
        
        super(SwinTransformerBlock, self).build(input_shape)
    
    def call(self, x, training=False):
        B = tf.shape(x)[0]
        H = tf.shape(x)[1]
        W = tf.shape(x)[2]
        C = tf.shape(x)[3]
        
        shortcut = x
        x = self.norm1(x)
        
        # Pad feature maps to multiples of window size
        pad_l = pad_t = 0
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = tf.pad(x, [[0, 0], [pad_t, pad_b], [pad_l, pad_r], [0, 0]])
        Hp = H + pad_b
        Wp = W + pad_r
        
        # Cyclic shift
        if self.shift_size > 0:
            shifted_x = tf.roll(x, shift=[-self.shift_size, -self.shift_size], axis=[1, 2])
        else:
            shifted_x = x
        
        # Partition windows
        x_windows = WindowPartition(self.window_size)(shifted_x)
        x_windows = tf.reshape(x_windows, [-1, self.window_size * self.window_size, C])
        
        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, training=training)
        
        # Merge windows
        attn_windows = tf.reshape(attn_windows, [-1, self.window_size, self.window_size, C])
        shifted_x = WindowReverse(self.window_size)(attn_windows, Hp, Wp)
        
        # Reverse cyclic shift
        if self.shift_size > 0:
            x = tf.roll(shifted_x, shift=[self.shift_size, self.shift_size], axis=[1, 2])
        else:
            x = shifted_x
        
        # Remove padding - Use tf.cond instead of Python if to handle symbolic tensors
        x = tf.cond(
            tf.logical_or(pad_r > 0, pad_b > 0),
            lambda: x[:, :H, :W, :],
            lambda: x
        )
        
        # FFN
        x = shortcut + self.drop_path(x, training=training)
        x = x + self.drop_path(self.mlp(self.norm2(x)), training=training)
        
        return x
    
    def compute_output_shape(self, input_shape):
        """Compute the output shape of the layer"""
        return input_shape
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'dim': self.dim,
            'num_heads': self.num_heads,
            'window_size': self.window_size,
            'shift_size': self.shift_size,
            'mlp_ratio': self.mlp_ratio,
            'dropout_rate': self.dropout_rate
        })
        return config


class PatchEmbedding(Layer):
    """
    Image to Patch Embedding for Swin Transformer
    """
    def __init__(self, patch_size=4, embed_dim=96, **kwargs):
        super(PatchEmbedding, self).__init__(**kwargs)
        self.patch_size = patch_size
        self.embed_dim = embed_dim
    
    def build(self, input_shape):
        self.proj = Conv2D(
            filters=self.embed_dim,
            kernel_size=self.patch_size,
            strides=self.patch_size,
            padding='valid',
            name='patch_embed_proj'
        )
        self.norm = LayerNormalization(epsilon=1e-5)
        super(PatchEmbedding, self).build(input_shape)
    
    def call(self, x):
        x = self.proj(x)
        x = self.norm(x)
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            'patch_size': self.patch_size,
            'embed_dim': self.embed_dim
        })
        return config


class PatchMerging(Layer):
    """
    Patch Merging Layer - Downsampling between stages
    """
    def __init__(self, dim, **kwargs):
        super(PatchMerging, self).__init__(**kwargs)
        self.dim = dim
    
    def build(self, input_shape):
        self.reduction = Dense(2 * self.dim, use_bias=False)
        self.norm = LayerNormalization(epsilon=1e-5)
        super(PatchMerging, self).build(input_shape)
    
    def call(self, x):
        B = tf.shape(x)[0]
        H = tf.shape(x)[1]
        W = tf.shape(x)[2]
        C = tf.shape(x)[3]
        
        # Pad to even dimensions
        pad_input = (H % 2 == 1) or (W % 2 == 1)
        if pad_input:
            x = tf.pad(x, [[0, 0], [0, H % 2], [0, W % 2], [0, 0]])
        
        # Merge 2x2 patches
        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        x = tf.concat([x0, x1, x2, x3], axis=-1)  # B H/2 W/2 4C
        
        x = self.norm(x)
        x = self.reduction(x)
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({'dim': self.dim})
        return config


def create_swin_encoder(inputs, config):
    """
    Create Swin Transformer encoder
    Returns features at multiple scales for skip connections
    """
    embed_dim = config['embed_dim']
    depths = config['depths']
    num_heads = config['num_heads']
    window_size = config['window_size']
    mlp_ratio = config['mlp_ratio']
    dropout_rate = config['dropout_rate']
    
    # Patch embedding
    x = PatchEmbedding(patch_size=config['patch_size'], embed_dim=embed_dim)(inputs)
    
    skip_connections = []
    
    # Build Swin Transformer stages
    for i_stage in range(len(depths)):
        # Build Swin Transformer blocks
        for i_block in range(depths[i_stage]):
            # Alternate between W-MSA and SW-MSA
            shift_size = 0 if (i_block % 2 == 0) else window_size // 2
            x = SwinTransformerBlock(
                dim=embed_dim * (2 ** i_stage),
                num_heads=num_heads[i_stage],
                window_size=window_size,
                shift_size=shift_size,
                mlp_ratio=mlp_ratio,
                dropout_rate=dropout_rate,
                name=f'swin_block_stage{i_stage}_block{i_block}'
            )(x)
        
        # Save features for skip connection
        skip_connections.append(x)
        
        # Patch merging (downsampling) between stages
        if i_stage < len(depths) - 1:
            x = PatchMerging(dim=embed_dim * (2 ** i_stage))(x)
    
    return x, skip_connections


def create_swin_decoder(encoded, skip_connections, num_classes=1, config=None):
    """
    Create decoder with skip connections from Swin encoder
    Upsamples from bottleneck back to original image size
    """
    embed_dim = config['embed_dim']
    
    # Reverse skip connections for decoding
    skip_connections = skip_connections[::-1]
    
    x = encoded
    
    # Decoder stages
    for i in range(len(skip_connections) - 1):
        # Upsample
        current_dim = embed_dim * (2 ** (len(skip_connections) - 1 - i))
        x = Conv2DTranspose(current_dim // 2, 2, strides=(2, 2), padding='same')(x)
        x = LayerNormalization(epsilon=1e-5)(x)
        x = Activation('gelu')(x)
        
        # Match spatial dimensions before concatenation
        skip = skip_connections[i + 1]
        H_skip = tf.shape(skip)[1]
        W_skip = tf.shape(skip)[2]
        H_x = tf.shape(x)[1]
        W_x = tf.shape(x)[2]
        
        # Resize x to match skip connection dimensions if needed
        x = tf.image.resize(x, [H_skip, W_skip], method='bilinear')
        
        # Concatenate with skip connection
        x = concatenate([skip, x], axis=-1)
        
        # Refinement convolutions
        x = Conv2D(current_dim // 2, 3, padding='same')(x)
        x = LayerNormalization(epsilon=1e-5)(x)
        x = Activation('gelu')(x)
        x = Dropout(0.1)(x)
    
    # Final upsampling to match input resolution
    # Current size: 60x60, need to reach 240x240
    x = Conv2DTranspose(embed_dim, 2, strides=(2, 2), padding='same')(x)  # 120x120
    x = LayerNormalization(epsilon=1e-5)(x)
    x = Activation('gelu')(x)
    
    x = Conv2DTranspose(embed_dim // 2, 2, strides=(2, 2), padding='same')(x)  # 240x240
    x = LayerNormalization(epsilon=1e-5)(x)
    x = Activation('gelu')(x)
    
    # Ensure final output is exactly 240x240
    x = tf.image.resize(x, [240, 240], method='bilinear')
    
    # Output layer
    outputs = Conv2D(num_classes, 1, activation='sigmoid')(x)
    
    return outputs


def create_swinunet(config=SWINUNET_CONFIG):
    """
    Create Swin-UNet model
    """
    img_size = config['img_size']
    in_channels = config['in_channels']
    num_classes = config['num_classes']
    
    # Input
    inputs = Input(shape=(img_size, img_size, in_channels))
    
    # Swin Encoder
    print("Building Swin Transformer Encoder...")
    encoded, skip_connections = create_swin_encoder(inputs, config)
    
    # Decoder with skip connections
    print("Building Decoder with skip connections...")
    outputs = create_swin_decoder(encoded, skip_connections, num_classes=num_classes, config=config)
    
    # Create model
    model = Model(inputs=inputs, outputs=outputs, name='SwinUNet')
    
    print("Swin-UNet Model Created Successfully!")
    return model


# ============================================================================
# Loss Functions and Metrics (Same as TransUNet)
# ============================================================================

def dice_coefficient(y_true, y_pred, smooth=1.0):
    """Dice coefficient for evaluation"""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)


def dice_loss(y_true, y_pred, smooth=1e-6):
    """Dice loss for training with smoothing to handle empty masks"""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    union = tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f)
    
    # Add smoothing to prevent division by zero and instability with empty masks
    dice = (2. * intersection + smooth) / (union + smooth)
    return 1 - dice


def focal_loss(y_true, y_pred, alpha=0.25, gamma=2.0):
    """
    Focal Loss to handle class imbalance
    Focuses on hard examples and reduces loss for well-classified examples
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1 - tf.keras.backend.epsilon())
    
    # Calculate focal loss for positive class (tumor)
    cross_entropy = -y_true * tf.math.log(y_pred)
    weight = alpha * y_true * tf.pow((1 - y_pred), gamma)
    focal = weight * cross_entropy
    
    # Calculate focal loss for negative class (background)
    bce_background = -(1 - alpha) * (1 - y_true) * tf.math.log(1 - y_pred) * tf.pow(y_pred, gamma)
    
    return tf.reduce_mean(focal + bce_background)


def tversky_loss(y_true, y_pred, alpha=0.7, beta=0.3, smooth=1.0):
    """
    Tversky loss - emphasizes false negatives (missed tumors)
    alpha: weight for false negatives
    beta: weight for false positives
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    
    true_pos = tf.reduce_sum(y_true_f * y_pred_f)
    false_neg = tf.reduce_sum(y_true_f * (1 - y_pred_f))
    false_pos = tf.reduce_sum((1 - y_true_f) * y_pred_f)
    
    tversky_index = (true_pos + smooth) / (true_pos + alpha * false_neg + beta * false_pos + smooth)
    return 1 - tversky_index


def combined_loss_improved(y_true, y_pred):
    """
    Improved combined loss with adaptive weighting for small/no tumor cases
    Combines Dice + BCE with stability for empty masks
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    smooth = 1e-6
    
    # Dice loss with smoothing
    dice = dice_loss(y_true, y_pred, smooth=smooth)
    
    # Binary cross-entropy (more stable for empty masks)
    bce = tf.keras.backend.mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))
    
    # Calculate tumor volume to detect small/no tumor cases
    tumor_present = tf.keras.backend.sum(y_true)
    
    # Adaptive weighting: reduce weight for very small or no tumor cases
    # If tumor_present < 100 pixels, reduce weight to 0.3, otherwise 1.0
    # Cast weight to match dice dtype for mixed precision compatibility
    weight = tf.where(tumor_present > 100.0, 1.0, 0.3)
    weight = tf.cast(weight, dtype=dice.dtype)
    
    # Combine with adaptive weighting - cast constants to match dtype
    combined = tf.cast(0.5, dtype=dice.dtype) * dice + tf.cast(0.5, dtype=bce.dtype) * bce
    return weight * combined


def combined_loss(y_true, y_pred):
    """Enhanced combined loss: Focal Loss + Dice loss for better hard example mining"""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    smooth = 1e-6
    
    # Use focal loss instead of BCE for better handling of hard examples
    focal = focal_loss(y_true, y_pred, alpha=LOSS_CONFIG['focal_loss_alpha'], gamma=LOSS_CONFIG['focal_loss_gamma'])
    dice = dice_loss(y_true, y_pred, smooth=smooth)
    # Cast constants to match tensor dtype for mixed precision compatibility
    return tf.cast(0.5, dtype=focal.dtype) * focal + tf.cast(0.5, dtype=dice.dtype) * dice


def iou_metric(y_true, y_pred):
    """Intersection over Union (IoU) metric - ensures values between 0 and 1"""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    y_pred = tf.cast(y_pred > 0.5, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) - intersection
    iou = (intersection + 1e-7) / (union + 1e-7)
    # Clip to ensure value is between 0 and 1
    return tf.clip_by_value(iou, 0.0, 1.0)


def post_process_prediction(prediction, min_tumor_size=20, apply_morphology=True, adaptive_threshold=True,
                            modality='combined'):
    """
    Post-process prediction with morphological operations and connected component analysis
    Removes small false positives and smooths boundaries.
    
    modality-aware threshold: FLAIR uses 0.4 (lower confidence), others use 0.5.
    Morphological opening is skipped when total predicted area is small to protect
    genuine small tumors at margin slices.
    """
    # Adaptive thresholding: if max prediction is low, likely no tumor
    if adaptive_threshold:
        max_pred = np.max(prediction)
        if max_pred < 0.2:  # Very weak prediction, likely no tumor (relaxed from 0.3)
            return np.zeros_like(prediction, dtype=np.float32)
        # Use adaptive threshold based on prediction strength
        threshold = 0.5 if max_pred > 0.6 else 0.55  # Less aggressive
    else:
        # Modality-specific static threshold: FLAIR predictions have lower peak confidence
        threshold = 0.4 if modality == 'flair' else 0.5
    
    prediction_binary = (prediction > threshold).astype(np.uint8)
    
    if apply_morphology and np.sum(prediction_binary) > 0:
        total_predicted = np.sum(prediction_binary)
        
        # Only apply opening when area is large enough; 3x3 opening erases ~9px components
        if total_predicted >= 100:
            kernel_open = np.ones((3, 3), np.uint8)
            prediction_binary = cv2.morphologyEx(prediction_binary, cv2.MORPH_OPEN, kernel_open)
        
        # Use 2x2 kernel for closing: fills tiny holes within each component
        # but does NOT bridge gaps between satellite lesions (unlike 3x3)
        kernel_close = np.ones((2, 2), np.uint8)
        prediction_binary = cv2.morphologyEx(prediction_binary, cv2.MORPH_CLOSE, kernel_close)
    
    # Remove small connected components
    if np.sum(prediction_binary) > 0:
        # Label connected components
        labeled_mask, num_features = label(prediction_binary)
        
        if num_features > 0:
            # Keep only the largest connected component(s) above threshold
            component_sizes = np.bincount(labeled_mask.flat)[1:]  # Exclude background
            
            # Filter components by size
            valid_components = []
            for i, size in enumerate(component_sizes, 1):
                if size >= min_tumor_size:
                    valid_components.append(i)
            
            if len(valid_components) > 0:
                # Keep valid components
                prediction_binary = np.isin(labeled_mask, valid_components).astype(np.uint8)
            else:
                # All components too small
                prediction_binary = np.zeros_like(prediction_binary)
    
    # Convert back to float for consistency
    return prediction_binary.astype(np.float32)


def calculate_conditional_metrics(y_true, y_pred, y_pred_binary):
    """
    Calculate metrics conditionally based on tumor presence
    Better handles cases with no tumor in ground truth
    All metrics are guaranteed to be between 0 and 1
    """
    # Ensure numpy arrays
    if hasattr(y_true, 'numpy'):
        y_true = y_true.numpy()
    if hasattr(y_pred, 'numpy'):
        y_pred = y_pred.numpy()
    if hasattr(y_pred_binary, 'numpy'):
        y_pred_binary = y_pred_binary.numpy()
    
    tumor_pixels_gt = np.sum(y_true)
    tumor_pixels_pred = np.sum(y_pred_binary)
    
    # Calculate metrics
    if tumor_pixels_gt > 0:
        # Standard metrics when tumor is present
        # Squeeze to ensure proper shape matching
        y_true_squeezed = np.squeeze(y_true)
        y_pred_binary_squeezed = np.squeeze(y_pred_binary)
        
        # Dice coefficient
        dice_result = dice_coefficient(y_true, y_pred)
        if hasattr(dice_result, 'numpy'):
            dice = float(dice_result.numpy())
        else:
            dice = float(dice_result)
        dice = np.clip(dice, 0.0, 1.0)
        
        # IoU - calculate directly with numpy for accuracy
        y_true_flat = y_true_squeezed.flatten()
        y_pred_binary_flat = y_pred_binary_squeezed.flatten()
        intersection = np.sum(y_true_flat * y_pred_binary_flat)
        union = np.sum(y_true_flat) + np.sum(y_pred_binary_flat) - intersection
        if union > 0:
            iou = intersection / union
        else:
            iou = 0.0
        iou = np.clip(iou, 0.0, 1.0)
        
        # F1 Score - calculate properly
        tp = np.sum(y_true_flat * y_pred_binary_flat)
        fp = np.sum((1 - y_true_flat) * y_pred_binary_flat)
        fn = np.sum(y_true_flat * (1 - y_pred_binary_flat))
        
        if tp + fp > 0:
            precision = tp / (tp + fp)
        else:
            precision = 0.0
        
        if tp + fn > 0:
            recall = tp / (tp + fn)
        else:
            recall = 0.0
        
        if precision + recall > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0
        
        f1 = np.clip(f1, 0.0, 1.0)
    else:
        # No tumor in ground truth - use specificity-based metrics
        if tumor_pixels_pred == 0:
            # Correctly predicted no tumor
            dice = 1.0
            iou = 1.0
            f1 = 1.0
        else:
            # False positive - predicted tumor where there is none
            dice = 0.0
            iou = 0.0
            f1 = 0.0
    
    return float(dice), float(iou), float(f1)


# ============================================================================
# Data Loading and Preprocessing (Same as TransUNet)
# ============================================================================

def augment_slice(image, mask):
    """
    Apply random data augmentation to image and mask
    Helps improve model generalization and reduce overfitting
    """
    if not AUGMENTATION_CONFIG['enabled']:
        return image, mask
    
    # Random rotation (±15 degrees)
    if np.random.random() > 0.5:
        angle = np.random.uniform(-AUGMENTATION_CONFIG['rotation_range'], 
                                  AUGMENTATION_CONFIG['rotation_range'])
        image = rotate(image, angle, axes=(0, 1), reshape=False, order=1)
        mask = rotate(mask, angle, axes=(0, 1), reshape=False, order=0)
    
    # Random horizontal flip
    if AUGMENTATION_CONFIG['flip_horizontal'] and np.random.random() > 0.5:
        image = np.flip(image, axis=1).copy()
        mask = np.flip(mask, axis=1).copy()
    
    # Random vertical flip
    if AUGMENTATION_CONFIG['flip_vertical'] and np.random.random() > 0.5:
        image = np.flip(image, axis=0).copy()
        mask = np.flip(mask, axis=0).copy()
    
    # Random brightness adjustment
    if np.random.random() > 0.5:
        brightness_factor = 1 + np.random.uniform(-AUGMENTATION_CONFIG['brightness_range'], 
                                                   AUGMENTATION_CONFIG['brightness_range'])
        image = np.clip(image * brightness_factor, 0, 1)
    
    # Random contrast adjustment
    if np.random.random() > 0.5:
        contrast_factor = 1 + np.random.uniform(-AUGMENTATION_CONFIG['contrast_range'], 
                                                AUGMENTATION_CONFIG['contrast_range'])
        mean = np.mean(image, axis=(0, 1), keepdims=True)
        image = np.clip((image - mean) * contrast_factor + mean, 0, 1)
    
    return image, mask


def load_nifti_file(filepath):
    """Load NIfTI file and return numpy array"""
    try:
        img = nib.load(filepath)
        data = img.get_fdata()
        return data
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None


def normalize_volume(volume):
    """Normalize volume to 0-1 range"""
    if np.max(volume) > 0:
        return (volume - np.min(volume)) / (np.max(volume) - np.min(volume))
    return volume


def extract_slices(patient_path, max_slices=5, modality='combined'):
    """Extract slices from a patient's MRI scans"""
    try:
        # Load modalities - try both .nii and .nii.gz extensions
        patient_name = os.path.basename(patient_path)
        
        # Try .nii first, then .nii.gz
        for ext in [".nii", ".nii.gz"]:
            t1ce_path = os.path.join(patient_path, patient_name + "_t1ce" + ext)
            flair_path = os.path.join(patient_path, patient_name + "_flair" + ext)
            seg_path = os.path.join(patient_path, patient_name + "_seg" + ext)
            
            if all(os.path.exists(p) for p in [t1ce_path, flair_path, seg_path]):
                break
        else:
            # Files not found with either extension
            return None, None
        
        t1ce = load_nifti_file(t1ce_path)
        flair = load_nifti_file(flair_path)
        seg = load_nifti_file(seg_path)
        
        if t1ce is None or flair is None or seg is None:
            return None, None
        
        # Normalize
        t1ce = normalize_volume(t1ce)
        flair = normalize_volume(flair)
        
        # Find slices with tumor (categorize by tumor size)
        tumor_slices = []
        large_tumor_slices = []  # Slices with substantial tumor
        
        for i in range(seg.shape[2]):
            tumor_pixels = np.sum(seg[:, :, i])
            if tumor_pixels > 100:  # Has significant tumor
                tumor_slices.append(i)
                if tumor_pixels > 500:  # Substantial tumor
                    large_tumor_slices.append(i)
        
        if len(tumor_slices) == 0:
            return None, None
        
        # Class balancing: prioritize slices with more tumor (70/30 split)
        # This helps the model learn tumor features better
        if len(large_tumor_slices) >= max_slices * 0.7:
            # Sample 70% from large tumor slices, 30% from all tumor slices
            n_large = int(max_slices * 0.7)
            n_regular = max_slices - n_large
            
            large_indices = np.linspace(0, len(large_tumor_slices) - 1, n_large, dtype=int)
            regular_indices = np.linspace(0, len(tumor_slices) - 1, n_regular, dtype=int)
            
            selected_slices = [large_tumor_slices[i] for i in large_indices]
            selected_slices += [tumor_slices[i] for i in regular_indices]
            selected_slices = list(set(selected_slices))[:max_slices]  # Remove duplicates
        else:
            # Not enough large tumor slices, use regular sampling
            selected_indices = np.linspace(0, len(tumor_slices) - 1, min(max_slices, len(tumor_slices)), dtype=int)
            selected_slices = [tumor_slices[i] for i in selected_indices]
        
        images = []
        masks = []
        
        for slice_idx in selected_slices:
            t1ce_slice = cv2.resize(t1ce[:, :, slice_idx], (240, 240))
            flair_slice = cv2.resize(flair[:, :, slice_idx], (240, 240))

            if modality == 't1ce':
                img_slice = np.expand_dims(t1ce_slice, axis=-1)
            elif modality == 'flair':
                img_slice = np.expand_dims(flair_slice, axis=-1)
            else:
                # Combined modality (legacy option)
                img_slice = np.stack([t1ce_slice, flair_slice], axis=-1)
            
            # Binary mask (any tumor class)
            mask_slice = cv2.resize(seg[:, :, slice_idx], (240, 240), interpolation=cv2.INTER_NEAREST)
            mask_slice = (mask_slice > 0).astype(np.float32)
            
            # Apply data augmentation
            img_slice, mask_slice = augment_slice(img_slice, mask_slice)
            
            images.append(img_slice)
            masks.append(mask_slice)
        
        return np.array(images), np.array(masks)
    
    except Exception as e:
        print(f"Error processing patient {patient_path}: {e}")
        return None, None


def find_patient_directories(data_path, max_depth=3):
    """Find BraTS patient directories from top-level or nested dataset layouts."""
    if not os.path.isdir(data_path):
        return []

    def has_brats_files(candidate_dir):
        patient_name = os.path.basename(candidate_dir)
        for ext in [".nii", ".nii.gz"]:
            t1ce_path = os.path.join(candidate_dir, patient_name + "_t1ce" + ext)
            flair_path = os.path.join(candidate_dir, patient_name + "_flair" + ext)
            seg_path = os.path.join(candidate_dir, patient_name + "_seg" + ext)
            if all(os.path.exists(p) for p in [t1ce_path, flair_path, seg_path]):
                return True
        return False

    # Fast path: direct children look like patient folders.
    direct_candidates = []
    try:
        for entry in os.listdir(data_path):
            candidate = os.path.join(data_path, entry)
            if os.path.isdir(candidate) and has_brats_files(candidate):
                direct_candidates.append(candidate)
    except Exception:
        pass

    if direct_candidates:
        return sorted(direct_candidates)

    # Fallback: nested scan for patient directories.
    nested_candidates = []
    base_depth = data_path.rstrip(os.sep).count(os.sep)
    for root, dirs, _ in os.walk(data_path):
        current_depth = root.rstrip(os.sep).count(os.sep) - base_depth
        if current_depth > max_depth:
            dirs[:] = []
            continue

        for d in dirs:
            candidate = os.path.join(root, d)
            if has_brats_files(candidate):
                nested_candidates.append(candidate)

    # Deduplicate while preserving order.
    return list(dict.fromkeys(sorted(nested_candidates)))


def load_dataset(data_path, max_patients=300, max_slices_per_patient=5, return_patient_ids=False, modality='combined'):
    """Load BraTS dataset"""
    print(f"\nLoading dataset from: {data_path}")
    print(f"Max patients: {max_patients}, Max slices per patient: {max_slices_per_patient}")
    print(f"Input modality: {modality.upper()}")
    
    patient_paths = find_patient_directories(data_path)
    patient_paths = patient_paths[:max_patients]
    print(f"Found {len(patient_paths)} patient directories")
    
    all_images = []
    all_masks = []
    all_patient_ids = []
    
    for patient_path in tqdm(patient_paths, desc="Loading patients"):
        patient_dir = os.path.basename(patient_path)
        images, masks = extract_slices(patient_path, max_slices=max_slices_per_patient, modality=modality)
        
        if images is not None and masks is not None:
            all_images.append(images)
            all_masks.append(masks)
            all_patient_ids.extend([patient_dir] * len(images))
    
    if len(all_images) == 0:
        raise ValueError("No valid patient data loaded!")
    
    X = np.concatenate(all_images, axis=0)
    y = np.concatenate(all_masks, axis=0)
    y = np.expand_dims(y, axis=-1)
    
    print(f"Loaded {X.shape[0]} slices from {len(all_images)} patients")
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"Memory usage: {get_memory_usage():.2f} MB")
    
    if return_patient_ids:
        patient_ids = np.array(all_patient_ids)
        return X, y, patient_ids

    return X, y


# ============================================================================
# Training
# ============================================================================

class ExcelMetricsLogger(Callback):
    """Save training and validation metrics to both Excel and CSV after each epoch"""
    def __init__(self, filepath, model_name):
        super().__init__()
        self.filepath = filepath
        self.model_name = model_name
        self.metrics_data = []
    
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        print(f"\n{self.model_name} - Epoch {epoch + 1} Metrics:")
        
        # Collect all metrics for this epoch
        epoch_data = {'Epoch': epoch + 1}
        
        # Add all available metrics from logs
        for key, value in logs.items():
            epoch_data[key] = value
            print(f"  {key}: {value:.6f}")
        
        self.metrics_data.append(epoch_data)
        
        # Save to both CSV and Excel
        self.save_to_csv()
        self.save_to_excel()
    
    def save_to_csv(self):
        """Save metrics to CSV file"""
        try:
            df = pd.DataFrame(self.metrics_data)
            csv_path = self.filepath.replace('.xlsx', '.csv')
            df.to_csv(csv_path, index=False)
            print(f"  ✓ Saved CSV metrics to: {csv_path}")
        except Exception as e:
            print(f"  ✗ Error saving CSV: {e}")
    
    def save_to_excel(self):
        """Save metrics to Excel file with formatting"""
        try:
            df = pd.DataFrame(self.metrics_data)
            
            # Create Excel workbook
            wb = Workbook()
            ws = wb.active
            ws.title = f"{self.model_name}_Metrics"
            
            # Add title row
            title_row = 1
            ws.merge_cells(f'A{title_row}:{chr(64 + len(df.columns))}{title_row}')
            title_cell = ws[f'A{title_row}']
            title_cell.value = f"{self.model_name} - Training & Validation Metrics"
            title_cell.font = Font(size=14, bold=True, color="FFFFFF")
            title_cell.alignment = Alignment(horizontal='center', vertical='center')
            title_cell.fill = PatternFill(start_color='366092', end_color='366092', fill_type='solid')
            
            # Add headers
            header_row = 2
            for col_idx, header in enumerate(df.columns, 1):
                cell = ws.cell(row=header_row, column=col_idx)
                cell.value = header.replace('_', ' ').title()
                cell.font = Font(bold=True, size=11)
                cell.fill = PatternFill(start_color='D3D3D3', end_color='D3D3D3', fill_type='solid')
                cell.alignment = Alignment(horizontal='center', vertical='center')
            
            # Add data rows
            for row_idx, (_, row_data) in enumerate(df.iterrows(), 3):
                for col_idx, value in enumerate(row_data, 1):
                    cell = ws.cell(row=row_idx, column=col_idx)
                    if isinstance(value, (int, np.integer)):
                        cell.value = int(value)
                    elif isinstance(value, (float, np.floating)):
                        cell.value = float(value)
                        cell.number_format = '0.000000'
                    else:
                        cell.value = value
                    cell.alignment = Alignment(horizontal='center', vertical='center')
            
            # Auto-adjust column widths
            for col_idx, column in enumerate(df.columns, 1):
                column_letter = chr(64 + col_idx)
                max_length = len(str(column))
                for row_idx in range(len(df)):
                    try:
                        cell_value = str(df.iloc[row_idx, col_idx - 1])
                        if len(cell_value) > max_length:
                            max_length = len(cell_value)
                    except:
                        pass
                adjusted_width = min(max_length + 3, 25)
                ws.column_dimensions[column_letter].width = adjusted_width
            
            # Save workbook
            wb.save(self.filepath)
            print(f"  ✓ Saved Excel metrics to: {self.filepath}")
            
        except Exception as e:
            print(f"  ✗ Error saving Excel: {e}")
            import traceback
            traceback.print_exc()

class PerEpochDataSaver(Callback):
    """
    Custom callback to save per-epoch train and test dataset predictions and metrics
    Saves both predictions (as numpy arrays) and detailed metrics (as CSV)
    """
    
    def __init__(self, train_data, val_data, model_name, results_path, 
                 save_predictions=True, save_metrics=True, max_samples=100):
        """
        Initialize PerEpochDataSaver callback
        
        Args:
            train_data: Training data generator or (X_train, y_train) tuple
            val_data: Validation data generator or (X_val, y_val) tuple
            model_name: Name of the model for file naming
            results_path: Base path to save results
            save_predictions: Whether to save prediction arrays (can be large)
            save_metrics: Whether to save detailed metrics CSV
            max_samples: Maximum number of samples to save predictions for (to limit file size)
        """
        super().__init__()
        self.train_data = train_data
        self.val_data = val_data
        self.model_name = model_name
        self.results_path = results_path
        self.save_predictions = save_predictions
        self.save_metrics = save_metrics
        self.max_samples = max_samples
        
        # Directory for epoch-wise data
        self.epoch_data_path = EPOCH_DATA_PATH
        
        # Initialize metrics storage
        self.all_metrics = []
        
        print(f"✅ PerEpochDataSaver initialized for {model_name}")
        print(f"   Epoch data path: {self.epoch_data_path}")
    
    def on_epoch_end(self, epoch, logs=None):
        """Called at the end of each epoch"""
        logs = logs or {}
        epoch_num = epoch + 1
        
        print(f"\n{'='*60}")
        print(f"Saving per-epoch data for {self.model_name} - Epoch {epoch_num}")
        print(f"{'='*60}")
        
        try:
            # Prepare epoch metrics dictionary
            epoch_metrics = {
                'epoch': epoch_num,
                'model': self.model_name,
            }
            
            # Add training and validation metrics from logs
            for key, value in logs.items():
                epoch_metrics[key] = float(value) if value is not None else None
            
            # Evaluate on training data samples
            print(f"📊 Evaluating on training data...")
            train_metrics, train_predictions = self._evaluate_on_data(
                self.train_data, 
                prefix='train',
                epoch_num=epoch_num
            )
            epoch_metrics.update(train_metrics)
            
            # Evaluate on validation data samples
            print(f"📊 Evaluating on validation data...")
            val_metrics, val_predictions = self._evaluate_on_data(
                self.val_data,
                prefix='val',
                epoch_num=epoch_num
            )
            epoch_metrics.update(val_metrics)
            
            # Add to metrics history
            self.all_metrics.append(epoch_metrics)
            
            # Save metrics to CSV
            if self.save_metrics:
                self._save_metrics_csv()
            
            print(f"✅ Epoch {epoch_num} data saved successfully!")
            print(f"{'='*60}\n")
            
        except Exception as e:
            print(f"⚠️ Error saving epoch {epoch_num} data: {e}")
            import traceback
            traceback.print_exc()
    
    def _evaluate_on_data(self, data, prefix='train', epoch_num=1):
        """
        Evaluate model on given data and compute detailed metrics
        
        Args:
            data: Data generator or (X, y) tuple
            prefix: 'train' or 'val' for metric naming
            epoch_num: Current epoch number
            
        Returns:
            metrics: Dictionary of computed metrics
            predictions: Dictionary with inputs, targets, and predictions
        """
        metrics = {}
        predictions = {'inputs': [], 'targets': [], 'predictions': []}
        
        try:
            # Extract samples from data
            if isinstance(data, tuple):
                # Data is (X, y) tuple
                X, y = data
                if len(X) > self.max_samples:
                    indices = np.random.choice(len(X), self.max_samples, replace=False)
                    X_sample = X[indices]
                    y_sample = y[indices]
                else:
                    X_sample = X
                    y_sample = y
            else:
                # Data is a generator
                X_sample, y_sample = self._sample_from_generator(data, self.max_samples)
            
            # Make predictions
            y_pred = self.model.predict(X_sample, verbose=0, batch_size=2)
            
            # Store predictions
            predictions['inputs'] = X_sample[:10]  # Save only first 10 for memory
            predictions['targets'] = y_sample[:10]
            predictions['predictions'] = y_pred[:10]
            
            # Compute metrics with consistent 0.5 threshold
            y_pred_binary = (y_pred > 0.5).astype(np.float32)
            y_true_flat = y_sample.squeeze(-1).flatten()  # Squeeze channel dim before flattening
            y_pred_flat = y_pred_binary.squeeze(-1).flatten()
            
            # Accuracy
            accuracy = np.mean(y_true_flat == y_pred_flat)
            metrics[f'{prefix}_accuracy_computed'] = float(accuracy)
            
            # True Positives, False Positives, False Negatives, True Negatives
            tp = np.sum((y_true_flat == 1) & (y_pred_flat == 1))
            fp = np.sum((y_true_flat == 0) & (y_pred_flat == 1))
            fn = np.sum((y_true_flat == 1) & (y_pred_flat == 0))
            tn = np.sum((y_true_flat == 0) & (y_pred_flat == 0))
            
            # Precision, Recall, F1 Score
            precision = tp / (tp + fp + 1e-7)
            recall = tp / (tp + fn + 1e-7)
            f1 = 2 * (precision * recall) / (precision + recall + 1e-7)
            
            metrics[f'{prefix}_precision'] = float(precision)
            metrics[f'{prefix}_recall'] = float(recall)
            metrics[f'{prefix}_f1_score'] = float(f1)
            
            # Dice Coefficient
            intersection = np.sum(y_true_flat * y_pred_flat)
            dice = (2.0 * intersection) / (np.sum(y_true_flat) + np.sum(y_pred_flat) + 1e-7)
            metrics[f'{prefix}_dice'] = float(dice)
            
            # IoU (Intersection over Union)
            union = np.sum(y_true_flat) + np.sum(y_pred_flat) - intersection
            iou = intersection / (union + 1e-7)
            metrics[f'{prefix}_iou'] = float(iou)
            
            # Specificity
            specificity = tn / (tn + fp + 1e-7)
            metrics[f'{prefix}_specificity'] = float(specificity)
            
            print(f"   {prefix.upper()} - Accuracy: {accuracy:.4f}, Dice: {dice:.4f}, IoU: {iou:.4f}")
            
        except Exception as e:
            print(f"   ⚠️ Error evaluating {prefix} data: {e}")
            import traceback
            traceback.print_exc()
        
        return metrics, predictions
    
    def _sample_from_generator(self, generator, max_samples):
        """Sample a limited number of batches from a generator"""
        X_samples = []
        y_samples = []
        total_samples = 0
        
        for batch_X, batch_y in generator:
            X_samples.append(batch_X)
            y_samples.append(batch_y)
            total_samples += len(batch_X)
            
            if total_samples >= max_samples:
                break
        
        if len(X_samples) == 0:
            return np.array([]), np.array([])
        
        X = np.concatenate(X_samples, axis=0)[:max_samples]
        y = np.concatenate(y_samples, axis=0)[:max_samples]
        
        return X, y
    
    def _save_metrics_csv(self):
        """Save all metrics to CSV file"""
        try:
            csv_file = os.path.join(self.epoch_data_path, f'{self.model_name}_per_epoch_metrics.csv')
            df = pd.DataFrame(self.all_metrics)
            df.to_csv(csv_file, index=False)
            print(f"   📊 Metrics CSV updated: {csv_file}")
            
        except Exception as e:
            print(f"   ⚠️ Error saving metrics CSV: {e}")


def train_swinunet(modality='combined'):
    """Train Swin-UNet model"""
    print("\n" + "=" * 80)
    print("TRAINING SWIN-UNET MODEL")
    print("=" * 80)
    
    # Load data
    print("\nStep 1: Loading dataset...")
    X, y = load_dataset(
        DATA_PATH, 
        max_patients=MEMORY_CONFIG['train_patients'],
        max_slices_per_patient=MEMORY_CONFIG['max_slices_per_patient'],
        modality=modality
    )
    
    # Split data
    print("\nStep 2: Splitting dataset...")
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Training set: {X_train.shape[0]} slices")
    print(f"Validation set: {X_val.shape[0]} slices")
    
    # Create model
    print("\nStep 3: Creating Swin-UNet model...")
    model_config = dict(SWINUNET_CONFIG)
    model_config['in_channels'] = 1 if modality in ['t1ce', 'flair'] else 2
    model = create_swinunet(model_config)
    
    # Print model summary
    print("\nModel Summary:")
    model.summary()
    
    # Compile model
    print("\nStep 4: Compiling model...")
    print("Using improved loss function: Focal + Dice + Tversky")
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss=combined_loss_improved,  # Use improved loss function
        metrics=[dice_coefficient, iou_metric, 'accuracy']
    )
    
    # Callbacks
    result_prefix = get_result_prefix(modality)
    model_weights_path = os.path.join(RESULTS_PATH, f"{result_prefix}_best.weights.h5")
    
    callbacks = [
        ModelCheckpoint(
            model_weights_path, 
            save_best_only=True, 
            monitor='val_dice_coefficient', 
            mode='max', 
            verbose=1,
            save_weights_only=True  # Save only weights to avoid HDF5 model structure issues
        ),
        EarlyStopping(patience=15, restore_best_weights=True, monitor='val_dice_coefficient', mode='max', verbose=1),
        ReduceLROnPlateau(monitor='val_dice_coefficient', factor=0.5, patience=7, min_lr=1e-7, mode='max', verbose=1),
        ExcelMetricsLogger(
            os.path.join(TRAIN_DATA_PATH, f"{result_prefix}_train.xlsx"),
            f"SwinUNet_Train_{modality.upper()}"
        ),
        PerEpochDataSaver(
            train_data=(X_train, y_train),
            val_data=(X_val, y_val),
            model_name=result_prefix,
            results_path=RESULTS_PATH,
            save_predictions=False,
            save_metrics=True,
            max_samples=50
        )
    ]
    
    # Train
    print("\nStep 5: Training model...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=MEMORY_CONFIG['training_batch_size'],
        epochs=MEMORY_CONFIG['max_epochs'],
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model weights and config
    final_weights_path = os.path.join(RESULTS_PATH, f"{result_prefix}_final.weights.h5")
    model.save_weights(final_weights_path)
    print(f"\nFinal model weights saved to: {final_weights_path}")
    
    # Save model config alongside weights so in_channels is preserved for evaluation
    import json
    config_path = os.path.join(RESULTS_PATH, f"{result_prefix}_config.json")
    with open(config_path, 'w') as f:
        json.dump({'in_channels': model_config['in_channels'], 'modality': modality}, f)
    print(f"Model config saved to: {config_path}")
    
    # Plot training history
    plot_training_history(history, modality=modality)
    
    return model, history


def plot_training_history(history, modality='combined'):
    """Plot training history"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss
    axes[0, 0].plot(history.history['loss'], label='Train Loss')
    axes[0, 0].plot(history.history['val_loss'], label='Val Loss')
    axes[0, 0].set_title('Model Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Dice Coefficient
    axes[0, 1].plot(history.history['dice_coefficient'], label='Train Dice')
    axes[0, 1].plot(history.history['val_dice_coefficient'], label='Val Dice')
    axes[0, 1].set_title('Dice Coefficient')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Dice')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # IoU
    axes[1, 0].plot(history.history['iou_metric'], label='Train IoU')
    axes[1, 0].plot(history.history['val_iou_metric'], label='Val IoU')
    axes[1, 0].set_title('IoU Metric')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('IoU')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Accuracy
    axes[1, 1].plot(history.history['accuracy'], label='Train Accuracy')
    axes[1, 1].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[1, 1].set_title('Accuracy')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    result_prefix = get_result_prefix(modality)
    plot_path = os.path.join(TRAIN_DATA_PATH, f"{result_prefix}_training_history.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to: {plot_path}")
    plt.close()


# ============================================================================
# Evaluation and Visualization
# ============================================================================

def test_time_augmentation(model, image, num_augmentations=4):
    """
    Apply test-time augmentation (TTA) for more robust predictions
    Averages predictions from multiple augmented versions
    """
    predictions = []
    
    # Original prediction
    pred = model.predict(image[np.newaxis, ...], batch_size=1, verbose=0)
    predictions.append(pred[0])
    
    if num_augmentations > 1:
        # Horizontal flip
        flipped_h = np.flip(image, axis=1).copy()
        pred_h = model.predict(flipped_h[np.newaxis, ...], batch_size=1, verbose=0)
        pred_h = np.flip(pred_h[0], axis=1)
        predictions.append(pred_h)
    
    if num_augmentations > 2:
        # Vertical flip
        flipped_v = np.flip(image, axis=0).copy()
        pred_v = model.predict(flipped_v[np.newaxis, ...], batch_size=1, verbose=0)
        pred_v = np.flip(pred_v[0], axis=0)
        predictions.append(pred_v)
    
    if num_augmentations > 3:
        # Both flips
        flipped_hv = np.flip(np.flip(image, axis=0), axis=1).copy()
        pred_hv = model.predict(flipped_hv[np.newaxis, ...], batch_size=1, verbose=0)
        pred_hv = np.flip(np.flip(pred_hv[0], axis=0), axis=1)
        predictions.append(pred_hv)
    
    # Average all predictions
    return np.mean(predictions, axis=0)


def evaluate_model(model, X_test, y_test, patient_ids=None, use_tta=False, modality='combined'):
    """Evaluate model on test set and save slice-wise and patient-wise metrics."""
    print("\nEvaluating model on test set...")
    
    # Predict with optional TTA
    if use_tta:
        print("Using Test-Time Augmentation (TTA) for robust predictions...")
        y_pred = []
        for i in tqdm(range(len(X_test)), desc="TTA Prediction"):
            pred = test_time_augmentation(model, X_test[i], num_augmentations=4)
            y_pred.append(pred)
        y_pred = np.array(y_pred)
    else:
        y_pred = model.predict(X_test, batch_size=MEMORY_CONFIG['prediction_batch_size'], verbose=1)
    
    y_pred_binary = (y_pred > 0.5).astype(np.float32)
    
    # Calculate metrics per sample
    dice_scores = []
    iou_scores = []
    accuracies = []
    losses = []
    f1_scores = []
    precisions = []
    recalls = []
    specificities = []
    fprs = []
    fnrs = []
    gt_pixels_list = []
    pred_pixels_list = []
    
    print("\nCalculating per-sample metrics with conditional evaluation...")
    for i in tqdm(range(len(y_test)), desc="Computing metrics"):
        # Apply post-processing - DISABLE adaptive threshold to avoid missing small tumors
        # Pass modality to use lower threshold for FLAIR
        y_pred_processed = post_process_prediction(
            y_pred[i], min_tumor_size=30, adaptive_threshold=False, modality=modality
        )
        y_pred_binary_processed = (y_pred_processed > 0.5).astype(np.float32)
        
        # Use conditional metrics that handle no-tumor cases properly
        dice, iou, f1 = calculate_conditional_metrics(
            y_test[i], y_pred_processed, y_pred_binary_processed
        )
        
        # Calculate accuracy - squeeze both to ensure shape compatibility
        y_true_squeezed = np.squeeze(y_test[i])  # Remove channel dimension if present
        y_pred_squeezed = np.squeeze(y_pred_binary_processed)  # Ensure 2D
        correct = np.sum((y_pred_squeezed == y_true_squeezed).astype(np.float32))
        total = y_true_squeezed.size
        accuracy = correct / total
        
        # Calculate additional clinical metrics
        y_true_flat = y_true_squeezed.flatten()
        y_pred_flat = y_pred_squeezed.flatten()
        
        tp = np.sum((y_true_flat == 1) & (y_pred_flat == 1))
        tn = np.sum((y_true_flat == 0) & (y_pred_flat == 0))
        fp = np.sum((y_true_flat == 0) & (y_pred_flat == 1))
        fn = np.sum((y_true_flat == 1) & (y_pred_flat == 0))
        tumor_pixels_pred = np.sum(y_pred_flat)
        
        # Precision (Positive Predictive Value)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        
        # Recall/Sensitivity: 1.0 only if BOTH GT and pred are empty (true negative),
        # 0.0 if GT is empty but pred is not (false positive), standard formula otherwise
        if (tp + fn) == 0:
            recall = 1.0 if tumor_pixels_pred == 0 else 0.0
        else:
            recall = tp / (tp + fn)
        
        # Specificity (True Negative Rate)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 1.0
        
        # False Positive Rate
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        
        # False Negative Rate (Miss Rate)
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        
        # Calculate loss using the same loss function used for training (combined_loss_improved)
        loss_tensor = combined_loss_improved(y_test[i:i+1], y_pred[i:i+1])
        if hasattr(loss_tensor, 'numpy'):
            loss_array = loss_tensor.numpy()
            loss_val = float(np.mean(loss_array))  # Take mean if array
        else:
            loss_val = float(loss_tensor)
        
        dice_scores.append(float(dice))
        iou_scores.append(float(iou))
        accuracies.append(float(accuracy))
        losses.append(float(loss_val))
        f1_scores.append(float(f1))
        precisions.append(float(precision))
        recalls.append(float(recall))
        specificities.append(float(specificity))
        fprs.append(float(fpr))
        fnrs.append(float(fnr))
        gt_pixels_list.append(int(np.sum(y_true_flat)))
        pred_pixels_list.append(int(tumor_pixels_pred))
    
    # Calculate summary statistics
    mean_dice = np.mean(dice_scores)
    std_dice = np.std(dice_scores)
    mean_iou = np.mean(iou_scores)
    std_iou = np.std(iou_scores)
    mean_accuracy = np.mean(accuracies)
    std_accuracy = np.std(accuracies)
    mean_loss = np.mean(losses)
    std_loss = np.std(losses)
    mean_f1 = np.mean(f1_scores)
    std_f1 = np.std(f1_scores)
    mean_precision = np.mean(precisions)
    std_precision = np.std(precisions)
    mean_recall = np.mean(recalls)
    std_recall = np.std(recalls)
    mean_specificity = np.mean(specificities)
    std_specificity = np.std(specificities)
    mean_fpr = np.mean(fprs)
    std_fpr = np.std(fprs)
    mean_fnr = np.mean(fnrs)
    std_fnr = np.std(fnrs)
    
    print(f"\nTest Set Evaluation Results:")
    print(f"  Mean Loss: {mean_loss:.6f} ± {std_loss:.6f}")
    print(f"  Mean Dice Coefficient: {mean_dice:.6f} ± {std_dice:.6f}")
    print(f"  Mean F1 Score: {mean_f1:.6f} ± {std_f1:.6f}")
    print(f"  Mean IoU: {mean_iou:.6f} ± {std_iou:.6f}")
    print(f"  Mean Accuracy: {mean_accuracy:.6f} ± {std_accuracy:.6f}")
    print(f"  Mean Precision: {mean_precision:.6f} ± {std_precision:.6f}")
    print(f"  Mean Recall/Sensitivity: {mean_recall:.6f} ± {std_recall:.6f}")
    print(f"  Mean Specificity: {mean_specificity:.6f} ± {std_specificity:.6f}")
    print(f"  Mean FPR: {mean_fpr:.6f} ± {std_fpr:.6f}")
    print(f"  Mean FNR: {mean_fnr:.6f} ± {std_fnr:.6f}")
    
    # Save detailed slice-wise metrics
    test_metrics_df = pd.DataFrame({
        'Sample': range(1, len(y_test) + 1),
        'Loss': losses,
        'Dice_Coefficient': dice_scores,
        'F1_Score': f1_scores,
        'IoU': iou_scores,
        'Accuracy': accuracies,
        'Precision': precisions,
        'Recall': recalls,
        'Specificity': specificities,
        'FPR': fprs,
        'FNR': fnrs,
        'GT_Pixels': gt_pixels_list,
        'Pred_Pixels': pred_pixels_list
    })

    if patient_ids is not None and len(patient_ids) == len(y_test):
        test_metrics_df.insert(1, 'Patient_ID', patient_ids)
    elif patient_ids is not None:
        print("⚠️ Patient IDs length does not match test set size. Patient-wise metrics will be skipped.")
        patient_ids = None
    
    result_prefix = get_result_prefix(modality)

    # Save slice-wise metrics to CSV
    slice_csv_path = os.path.join(TEST_DATA_PATH, f"{result_prefix}_test_slice_wise.csv")
    test_metrics_df.to_csv(slice_csv_path, index=False)
    print(f"\n✓ Saved slice-wise test metrics to CSV: {slice_csv_path}")

    # Backward-compatible filename
    csv_path = os.path.join(TEST_DATA_PATH, f"{result_prefix}_test.csv")
    test_metrics_df.to_csv(csv_path, index=False)
    print(f"\n✓ Saved detailed test metrics to CSV: {csv_path}")
    
    # Save to Excel with formatting
    excel_path = os.path.join(TEST_DATA_PATH, f"{result_prefix}_test.xlsx")
    save_test_metrics_to_excel(test_metrics_df, excel_path, mean_loss, mean_dice, mean_f1, mean_iou, mean_accuracy, 
                                std_loss, std_dice, std_f1, std_iou, std_accuracy)
    
    # Save summary statistics
    summary_df = pd.DataFrame({
        'Metric': ['Loss', 'Dice Coefficient', 'F1 Score', 'IoU', 'Accuracy'],
        'Mean': [mean_loss, mean_dice, mean_f1, mean_iou, mean_accuracy],
        'Std Dev': [std_loss, std_dice, std_f1, std_iou, std_accuracy],
        'Min': [np.min(losses), np.min(dice_scores), np.min(f1_scores), np.min(iou_scores), np.min(accuracies)],
        'Max': [np.max(losses), np.max(dice_scores), np.max(f1_scores), np.max(iou_scores), np.max(accuracies)]
    })
    
    summary_csv_path = os.path.join(TEST_DATA_PATH, f"{result_prefix}_test_summary.csv")
    summary_df.to_csv(summary_csv_path, index=False)
    print(f"✓ Saved summary test metrics to CSV: {summary_csv_path}")

    if patient_ids is not None:
        patient_metrics_df = test_metrics_df.groupby('Patient_ID', as_index=False).agg({
            'Loss': 'mean',
            'Dice_Coefficient': 'mean',
            'F1_Score': 'mean',
            'IoU': 'mean',
            'Accuracy': 'mean',
            'Precision': 'mean',
            'Recall': 'mean',
            'Specificity': 'mean',
            'FPR': 'mean',
            'FNR': 'mean',
            'Sample': 'count'
        }).rename(columns={'Sample': 'Slice_Count'})

        patient_csv_path = os.path.join(TEST_DATA_PATH, f"{result_prefix}_test_patient_wise.csv")
        patient_metrics_df.to_csv(patient_csv_path, index=False)
        print(f"✓ Saved patient-wise test metrics to CSV: {patient_csv_path}")

        patient_summary_df = pd.DataFrame({
            'Metric': ['Loss', 'Dice Coefficient', 'F1 Score', 'IoU', 'Accuracy', 'Precision', 'Recall', 'Specificity', 'FPR', 'FNR'],
            'Mean': [
                patient_metrics_df['Loss'].mean(),
                patient_metrics_df['Dice_Coefficient'].mean(),
                patient_metrics_df['F1_Score'].mean(),
                patient_metrics_df['IoU'].mean(),
                patient_metrics_df['Accuracy'].mean(),
                patient_metrics_df['Precision'].mean(),
                patient_metrics_df['Recall'].mean(),
                patient_metrics_df['Specificity'].mean(),
                patient_metrics_df['FPR'].mean(),
                patient_metrics_df['FNR'].mean()
            ],
            'Std Dev': [
                patient_metrics_df['Loss'].std(),
                patient_metrics_df['Dice_Coefficient'].std(),
                patient_metrics_df['F1_Score'].std(),
                patient_metrics_df['IoU'].std(),
                patient_metrics_df['Accuracy'].std(),
                patient_metrics_df['Precision'].std(),
                patient_metrics_df['Recall'].std(),
                patient_metrics_df['Specificity'].std(),
                patient_metrics_df['FPR'].std(),
                patient_metrics_df['FNR'].std()
            ]
        })

        patient_summary_path = os.path.join(TEST_DATA_PATH, f"{result_prefix}_test_patient_wise_summary.csv")
        patient_summary_df.to_csv(patient_summary_path, index=False)
        print(f"✓ Saved patient-wise summary metrics to CSV: {patient_summary_path}")
    
    return y_pred_binary, dice_scores, iou_scores, accuracies


def save_test_metrics_to_excel(df, filepath, mean_loss, mean_dice, mean_f1, mean_iou, mean_accuracy, 
                                std_loss, std_dice, std_f1, std_iou, std_accuracy):
    """Save test metrics to Excel with formatting"""
    try:
        wb = Workbook()
        ws = wb.active
        ws.title = "Test Metrics"
        
        # Title
        ws.merge_cells('A1:F1')
        title_cell = ws['A1']
        title_cell.value = "Swin-UNet - Test Set Evaluation Metrics"
        title_cell.font = Font(size=14, bold=True, color="FFFFFF")
        title_cell.alignment = Alignment(horizontal='center', vertical='center')
        title_cell.fill = PatternFill(start_color='366092', end_color='366092', fill_type='solid')
        
        # Summary statistics
        ws['A3'] = "Summary Statistics"
        ws['A3'].font = Font(bold=True, size=12)
        ws['A3'].fill = PatternFill(start_color='D3D3D3', end_color='D3D3D3', fill_type='solid')
        
        ws['A4'] = "Metric"
        ws['B4'] = "Mean"
        ws['C4'] = "Std Dev"
        for cell in [ws['A4'], ws['B4'], ws['C4']]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color='E8E8E8', end_color='E8E8E8', fill_type='solid')
        
        ws['A5'] = "Loss"
        ws['B5'] = mean_loss
        ws['C5'] = std_loss
        ws['A6'] = "Dice Coefficient"
        ws['B6'] = mean_dice
        ws['C6'] = std_dice
        ws['A7'] = "F1 Score"
        ws['B7'] = mean_f1
        ws['C7'] = std_f1
        ws['A8'] = "IoU"
        ws['B8'] = mean_iou
        ws['C8'] = std_iou
        ws['A9'] = "Accuracy"
        ws['B9'] = mean_accuracy
        ws['C9'] = std_accuracy
        
        # Format summary numbers
        for row in range(5, 10):
            for col in ['B', 'C']:
                ws[f'{col}{row}'].number_format = '0.000000'
        
        # Per-sample metrics header
        ws['A11'] = "Per-Sample Metrics"
        ws['A11'].font = Font(bold=True, size=12)
        ws['A11'].fill = PatternFill(start_color='D3D3D3', end_color='D3D3D3', fill_type='solid')
        
        # Headers for detailed metrics
        header_row = 12
        for col_idx, header in enumerate(df.columns, 1):
            cell = ws.cell(row=header_row, column=col_idx)
            cell.value = header.replace('_', ' ')
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color='E8E8E8', end_color='E8E8E8', fill_type='solid')
            cell.alignment = Alignment(horizontal='center')
        
        # Data rows
        for row_idx, (_, row_data) in enumerate(df.iterrows(), header_row + 1):
            for col_idx, value in enumerate(row_data, 1):
                cell = ws.cell(row=row_idx, column=col_idx)
                if isinstance(value, (float, np.floating)):
                    cell.value = float(value)
                    cell.number_format = '0.000000'
                else:
                    cell.value = value
                cell.alignment = Alignment(horizontal='center')
        
        # Adjust column widths
        for col in ['A', 'B', 'C', 'D', 'E', 'F']:
            ws.column_dimensions[col].width = 20
        
        wb.save(filepath)
        print(f"✓ Saved detailed test metrics to Excel: {filepath}")
        
    except Exception as e:
        print(f"✗ Error saving test metrics to Excel: {e}")
        import traceback
        traceback.print_exc()


def visualize_predictions(X_test, y_test, y_pred, dice_scores, num_samples=5, modality='combined'):
    """
    Visualize model predictions with rich color overlays and per-slice metrics.
    Automatically selects the Best, Median, and Worst slices based on Dice scores.
    """
    if dice_scores is not None and len(dice_scores) >= 3:
        sorted_indices = np.argsort(dice_scores)
        worst_idx = sorted_indices[0]
        best_idx = sorted_indices[-1]
        median_idx = sorted_indices[len(sorted_indices)//2]
        
        avail_indices = [i for i in range(len(X_test)) if i not in (best_idx, median_idx, worst_idx)]
        n_random = min(len(avail_indices), max(0, num_samples - 3))
        random_indices = np.random.choice(avail_indices, n_random, replace=False) if n_random > 0 else []
        
        indices = [best_idx, median_idx, worst_idx] + list(random_indices)
        categories = ['Best', 'Median', 'Worst'] + ['Random'] * len(random_indices)
    else:
        indices = np.random.choice(len(X_test), min(num_samples, len(X_test)), replace=False)
        categories = ['Random'] * len(indices)

    for idx, category in zip(indices, categories):
        # Use first channel (T1CE or FLAIR) for the background brain image
        brain = X_test[idx, :, :, 0]  
        gt_mask = np.squeeze(y_test[idx])
        prob_map = np.squeeze(y_pred[idx])
        
        pred_processed = post_process_prediction(y_pred[idx], min_tumor_size=20, adaptive_threshold=True, modality=modality)
        pred_mask = np.squeeze(pred_processed)
        
        gt_f = gt_mask.flatten()
        pr_f = pred_mask.flatten()
        intersection = np.sum(gt_f * pr_f)
        union = np.sum(gt_f) + np.sum(pr_f)
        if np.sum(gt_f) > 0:
            slice_dice = (2.0 * intersection) / union if union > 0 else 0.0
            slice_iou  = intersection / (union - intersection) if (union - intersection) > 0 else 0.0
        else:
            slice_dice = 1.0 if np.sum(pr_f) == 0 else 0.0
            slice_iou  = slice_dice
            
        brain_norm = (brain - brain.min()) / (brain.max() - brain.min() + 1e-8)
        brain_rgb  = np.stack([brain_norm, brain_norm, brain_norm], axis=-1)
        
        gt_overlay = brain_rgb.copy()
        gt_overlay[gt_mask > 0, 0] = 0.0
        gt_overlay[gt_mask > 0, 1] = 0.9
        gt_overlay[gt_mask > 0, 2] = 0.2
        
        pred_overlay = brain_rgb.copy()
        pred_overlay[pred_mask > 0, 0] = 0.9
        pred_overlay[pred_mask > 0, 1] = 0.2
        pred_overlay[pred_mask > 0, 2] = 0.2
        
        contour_img = brain_rgb.copy()
        overlap  = (gt_mask > 0) & (pred_mask > 0)
        gt_only  = (gt_mask > 0) & (pred_mask == 0)
        pred_only= (gt_mask == 0) & (pred_mask > 0)
        contour_img[overlap,  :] = [1.0, 1.0, 0.0]
        contour_img[gt_only,  :] = [0.0, 1.0, 0.3]
        contour_img[pred_only,:] = [1.0, 0.2, 0.2]
        
        fig, axes = plt.subplots(1, 5, figsize=(25, 5))
        fig.patch.set_facecolor('#0d0d0d')
        
        titles = [
            f'Input ({modality.upper()})',
            'GT Overlay (green)',
            'Prediction Overlay (red)',
            'Overlap Map\n(yellow=TP, green=FN, red=FP)',
            'Prob. Heatmap',
        ]
        images = [brain_norm, gt_overlay, pred_overlay, contour_img, prob_map]
        cmaps  = ['gray', None, None, None, 'hot']
        
        for ax, img, title, cmap in zip(axes, images, titles, cmaps):
            if cmap is not None:
                ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
            else:
                ax.imshow(np.clip(img, 0, 1))
            ax.set_title(title, color='white', fontsize=9, pad=4)
            ax.axis('off')
            ax.set_facecolor('#0d0d0d')
            for spine in ax.spines.values():
                spine.set_edgecolor('#444444')
                
        fig.text(
            0.5, 0.01,
            f'[{category} Case]  Slice #{idx}  |  Dice: {slice_dice:.4f}  |  IoU: {slice_iou:.4f}  '
            f'|  GT pixels: {int(np.sum(gt_mask))}  |  Pred pixels: {int(np.sum(pred_mask))}',
            ha='center', va='bottom', color='#cccccc', fontsize=10,
            bbox=dict(facecolor='#1a1a1a', edgecolor='#444', boxstyle='round,pad=0.4')
        )
        
        plt.tight_layout(rect=[0, 0.06, 1, 1])
        result_prefix = get_result_prefix(modality)
        save_path = os.path.join(SEGMENTED_IMAGES_PATH, f"{result_prefix}_prediction_{category}_{idx}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f"Saved visualization: {save_path} (Dice={slice_dice:.4f})")
        plt.close()


# ============================================================================
# Main Execution
# ============================================================================

def main():
    """Main execution function"""
    print("\n" + "=" * 80)
    print("SWIN-UNET BRAIN TUMOR SEGMENTATION")
    print("=" * 80)
    print(f"Start Time: {datetime.datetime.now()}")
    print(f"Initial Memory Usage: {get_memory_usage():.2f} MB")

    if MODALITY_CONFIG['run_separate_modalities']:
        run_modalities = MODALITY_CONFIG['modalities']
    else:
        run_modalities = ['combined']
    
    try:
        for modality in run_modalities:
            print("\n" + "=" * 80)
            print(f"RUNNING SWIN-UNET FOR MODALITY: {modality.upper()}")
            print("=" * 80)

            # Train model
            model, history = train_swinunet(modality=modality)

            # Load test data
            print("\n" + "=" * 80)
            print(f"TESTING SWIN-UNET MODEL ({modality.upper()})")
            print("=" * 80)

            print("\nLoading test dataset...")
            X_test, y_test, test_patient_ids = load_dataset(
                DATA_PATH,
                max_patients=50,
                max_slices_per_patient=MEMORY_CONFIG['max_slices_evaluation'],
                return_patient_ids=True,
                modality=modality
            )

            # Evaluate with optional TTA
            print(f"\nTest-Time Augmentation (TTA): {'Enabled' if INFERENCE_CONFIG['use_tta'] else 'Disabled'}")
            print(f"Post-Processing: {'Enabled' if INFERENCE_CONFIG['post_process'] else 'Disabled'}")
            y_pred, dice_scores, iou_scores, accuracies = evaluate_model(
                model,
                X_test,
                y_test,
                patient_ids=test_patient_ids,
                use_tta=INFERENCE_CONFIG['use_tta'],
                modality=modality
            )

            # Visualize
            visualize_predictions(X_test, y_test, y_pred, dice_scores, num_samples=10, modality=modality)
        
        print("\n" + "=" * 80)
        print("TRAINING AND EVALUATION COMPLETE!")
        print("=" * 80)
        print(f"End Time: {datetime.datetime.now()}")
        print(f"Final Memory Usage: {get_memory_usage():.2f} MB")
        
    except Exception as e:
        print(f"\nError during execution: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Cleanup
        gc.collect()
        if tf.config.list_physical_devices('GPU'):
            tf.keras.backend.clear_session()


if __name__ == "__main__":
    main()
