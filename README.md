Implementation and Comparative Study of VAE and DDPM for Image Generation

## 1. Introduction
Deep generative models aim to learn the underlying probability distribution of a dataset in order to generate new samples that resemble the original data. In recent years, generative models have achieved remarkable success in computer vision tasks such as image synthesis, data augmentation, and representation learning.

This project focuses on implementing and comparing two important generative models:
- Variational Autoencoder (VAE)
- Denoising Diffusion Probabilistic Model (DDPM)

Both models were implemented from scratch using the PyTorch library. The objective of this work is to analyze the architectural differences between these models and evaluate their performance in terms of image quality, diversity, and realism.

The models were trained on the CIFAR-10 dataset and evaluated using both quantitative metrics and qualitative visual analysis.

---
## 2. Dataset
The dataset used in this project is CIFAR-10, which is a widely used benchmark dataset for image generation and classification tasks.

### Dataset Characteristics
- Total images: 60,000
- Training images: 50,000
- Test images: 10,000
- Image size: 32 × 32
- Number of classes: 10

Example classes include:
- airplane
- automobile
- bird
- cat
- deer
- dog
- frog
- horse
- ship
- truck

### Preprocessing
The following preprocessing steps were applied before training:
1. Images were normalized to the range [-1, 1].
2. Random horizontal flip augmentation was applied to improve generalization.
3. Images were converted to tensors suitable for neural network training.

These steps help stabilize training and improve model robustness.

---
## 3. Variational Autoencoder (VAE)
### 3.1 Model Overview
The Variational Autoencoder (VAE) is a probabilistic generative model that learns a latent representation of the input data.

Instead of mapping each input image to a fixed latent vector, the VAE learns a probability distribution over the latent space.

The architecture consists of two main components:
1. Encoder
2. Decoder

The encoder transforms an input image into the parameters of a Gaussian distribution (mean and variance). A latent vector is sampled from this distribution and passed to the decoder, which reconstructs the image.

### 3.2 VAE Architecture (Implemented Model)
The implemented VAE includes several architectural improvements.

**Encoder**
The encoder contains:
- Convolutional layers
- Residual blocks
- Downsampling layers
- Fully connected layers

The encoder outputs:
- Mean vector (μ)
- Log variance (log σ²)

**Residual Blocks**
Residual blocks were added to improve gradient flow and allow deeper architectures without training instability.
This improves feature extraction compared to a simple convolutional architecture.

**Latent Space Sampling**
The reparameterization trick is used to allow backpropagation through the sampling process:
`z = μ + σ · ε`
where:
`ε ~ N(0,1)`

**Decoder**
The decoder reconstructs the image from the latent vector using:
- Fully connected layers
- Transposed convolution layers
- Upsampling layers
- Activation functions

The output is an image with the same resolution as the original CIFAR-10 input.

### 3.3 VAE Loss Function
The VAE loss consists of two components.

**1. Reconstruction Loss**
Measures how well the generated image matches the original input.
In this implementation:
- Mean Squared Error (MSE)
- Structural Similarity Index (SSIM)

Adding SSIM improves perceptual quality.

**2. KL Divergence Loss**
The KL divergence forces the latent distribution to remain close to a standard normal distribution:
`KL(q(z|x) || N(0,1))`

This ensures that the latent space is continuous and smooth.

**Final Loss**
The total VAE loss is:
`Loss = Reconstruction + KL Divergence`

### 3.4 VAE Training
Training settings:
- Epochs: 100
- Batch size: 128
- Optimizer: Adam
- Dataset: CIFAR-10

Checkpoint loading was implemented to avoid retraining if the model was already trained.

### 3.5 VAE Results
The generated images from the VAE capture the general structure of CIFAR-10 objects.
However, they often appear:
- slightly blurry
- lacking fine texture details

This behavior is common in VAEs due to their probabilistic reconstruction objective.

---
## 4. Denoising Diffusion Probabilistic Model (DDPM)
### 4.1 Model Overview
The DDPM is a generative model based on a diffusion process.
The main idea is:
1. Gradually add noise to images
2. Train a neural network to remove the noise step by step

During generation:
- The model starts from pure noise
- It progressively denoises the image until a realistic sample appears.

### 4.2 Forward Diffusion Process
In the forward process, Gaussian noise is added to the image across multiple timesteps.
After enough steps, the image becomes pure Gaussian noise.
This process is fixed and does not require learning.

### 4.3 Noise Scheduler
In this implementation, a Cosine Noise Scheduler was used.
Cosine scheduling distributes noise more smoothly across timesteps and improves sample quality compared to a linear schedule.
The schedule follows the equation:
`α_t = cos²(((t/T + s)/(1+s)) * (π/2))`

This produces a smoother diffusion process.

### 4.4 Reverse Diffusion Process
The reverse process is learned using a neural network that predicts the noise added at each timestep.
The model gradually removes noise and reconstructs a clean image.

### 4.5 Denoising Network Architecture
The denoising model is implemented using a U-Net architecture.
Key components include:
- Convolutional layers
- Residual blocks
- Downsampling and upsampling paths
- Skip connections
- Attention layers
- Sinusoidal positional embeddings for time steps

The base channel width was set to 128, allowing higher capacity for feature learning.

### 4.6 EMA (Exponential Moving Average)
An EMA model was used during training.
EMA maintains a smoothed version of the model weights and improves the stability and quality of generated images.
EMA is commonly used in diffusion models to produce better samples.

### 4.7 DDPM Training
Training configuration:
- Epochs: 110
- Batch size: 128
- Loss function: Mean Squared Error
- Auto-resume training
- Periodic checkpoint saving

Mixed precision training was disabled to maintain numerical stability.

---
## 5. Evaluation Metrics
Two quantitative metrics were used to evaluate model performance.

### 5.1 Fréchet Inception Distance (FID)
The Fréchet Inception Distance (FID) measures the similarity between real and generated image distributions.
Lower FID scores indicate better quality and more realistic images.

FID compares:
- feature statistics of real images
- feature statistics of generated images
using a pretrained Inception network.

### 5.2 Inception Score (IS)
The Inception Score evaluates:
- image quality
- diversity of generated samples

Higher values indicate better generative performance.

---
## 6. Evaluation Procedure
To compare the two models:
1. 512 samples were generated from each model.
2. Generated images were compared against real CIFAR-10 test images.
3. Both FID and Inception Score were calculated.
4. Visual comparisons were also performed.

---
## 7. Qualitative Results

**VAE**
Observations:
- Images are recognizable
- Some objects resemble CIFAR-10 categories
- Images are often blurry
- Limited texture details

**DDPM**
Observations:
- Sharper and more realistic images
- Better texture representation
- Higher visual diversity
- More stable generation quality

---
## 8. Comparison Between VAE and DDPM

| Feature | VAE | DDPM |
| :--- | :--- | :--- |
| Training Speed | Fast | Slow |
| Sampling Speed | Fast | Slow |
| Image Quality | Moderate | High |
| Model Complexity | Low | High |
| Realism | Lower | Higher |

The DDPM produces significantly higher-quality images but requires much longer training time and more computational resources.

---
## 9. Conclusion
This project implemented and compared two important generative models: the Variational Autoencoder (VAE) and the Denoising Diffusion Probabilistic Model (DDPM).

Both models were trained on the CIFAR-10 dataset and evaluated using quantitative metrics and qualitative analysis.

The results show that:
- VAE is efficient and fast but tends to generate blurry images.
- DDPM produces significantly more realistic images but requires higher computational cost and longer training.

Overall, diffusion-based models represent a major advancement in generative modeling and currently achieve state-of-the-art performance in image synthesis tasks.

---
## 10. How to Reproduce the Results

To reproduce the results and train both models from scratch as described in this report, follow these steps:

### Kaggle Environment (Recommended)
This method is fully self-contained and avoids local GPU memory issues:
1. Navigate to **Kaggle** and create a new notebook.
2. Go to **File → Import Notebook** and upload the `notebook.ipynb` file from this repository.
3. In the Kaggle sidebar settings, set the **Accelerator** to **GPU T4 x2**.
4. Click **Run All**. The notebook will automatically:
   - Download the CIFAR-10 dataset.
   - Train the VAE for 100 epochs (auto-saving checkpoints).
   - Train the DDPM for 110 epochs (utilizing `DataParallel` and auto-resume if the session disconnects).
   - Generate sample 512 image grids and compute the benchmark Fréchet Inception Distance (FID) and Inception Scores (IS).

### Local Environment
If you prefer running the code on a local machine with a high VRAM GPU:
1. Clone this repository and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train the VAE model:
   ```bash
   python train_vae.py --epochs 100 --batch_size 128
   ```
3. Train the DDPM model:
   ```bash
   python train_ddpm.py --epochs 110 --batch_size 128
   ```
4. Generate the comparative metrics:
   ```bash
   python evaluate.py --model vae --num_samples 512
   python evaluate.py --model ddpm --num_samples 512
   ```
