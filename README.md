# Movie Plot Generator

A creative application that generates movie plots using a fine-tuned GPT-2 model, trained on the Wikipedia Movie Plots dataset from Kaggle. The application features a user-friendly Streamlit frontend and is hosted on Hugging Face Spaces for easy access. This project showcases natural language processing and model fine-tuning to produce coherent and imaginative movie plot ideas based on user prompts.

## Features
- **Fine-tuned GPT-2 Model**: Trained on a dataset of 34,886 movie plots, focusing solely on the plot descriptions for targeted fine-tuning.
- **Streamlit Frontend**: Interactive interface for users to input prompts and generate movie plots with customizable output length.
- **Hosted on Hugging Face**: Deployed on Hugging Face Spaces for seamless access.
- **Safe Generation**: Includes filters to block inappropriate content (e.g., harmful phrases like "suicide" or "gunshot").
- **Lightweight and Efficient**: Optimized for local and cloud deployment with GPU support.

## Dataset
The model was fine-tuned using the [Wikipedia Movie Plots dataset](https://www.kaggle.com/datasets/jrobischon/wikipedia-movie-plots) from Kaggle, containing 34,886 unique movie plots. Only the `Plot` column was used, renamed to `text` for training, ensuring focused learning on plot narratives.

## Setup Instructions

### Running Locally
Follow these steps to set up and run the Movie Plot Generator on your local machine:

#### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- Git (for cloning the repository)
- Optional: GPU with CUDA support for faster model inference

#### Installation
1. **Clone the Repository**:
   ```bash
   git clone https://github.com/your-username/movie-plot-generator.git
   cd movie-plot-generator
   ```

2. **Create a Virtual Environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install torch transformers streamlit
   ```

4. **Download the Fine-tuned Model**:
   - The fine-tuned GPT-2 model is included in the repository under the `my_finetuned_gpt2` directory. If not present, download it from the provided link in the repository or re-fine-tune using the `movie-plot-fine-tune-gpt2.ipynb` notebook (see Fine-Tuning section).
   [Fine tuned model download from hugface ](https://huggingface.co/spaces/sh4hebx/movie-plot-generator)

5. **Run the Streamlit App**:
   ```bash
   streamlit run app.py
   ```
   This will launch the app in your default browser at `http://localhost:8501`.

#### Notes
- Ensure you have sufficient disk space (~500MB) for the fine-tuned GPT-2 model.
- If using a GPU, verify CUDA compatibility with `torch.cuda.is_available()` in Python.
- The app requires an active internet connection for initial package installation but runs offline afterward.

### Accessing the Deployed Version
The application is hosted on Hugging Face Spaces for easy access without local setup:
- **Live Link**: [Movie Plot Generator on Hugging Face](https://huggingface.co/spaces/sh4hebx/movie-plot-generator)
- Simply visit the link, enter a prompt, adjust the max length slider, and click "Generate" to create a movie plot.

## Fine-Tuning the Model
The model was fine-tuned using the `movie-plot-fine-tune-gpt2.ipynb` notebook. To replicate or modify the fine-tuning process:

1. **Set Up Environment**:
   - Use a platform like Google Colab with GPU support or a local machine with a compatible GPU.
   - Install dependencies:
     ```bash
     pip install transformers datasets accelerate pandas numpy torch
     ```

2. **Download Dataset**:
   - Obtain the Wikipedia Movie Plots dataset from Kaggle: [wiki_movie_plots_deduped.csv](hhttps://www.kaggle.com/datasets/jrobischon/wikipedia-movie-plots).
   - Place it in your working directory or update the file path in the notebook.

3. **Run the Notebook**:
   - Execute the `movie-plot-fine-tune-gpt2.ipynb` notebook to preprocess the dataset, tokenize it, and fine-tune the GPT-2 model.
   - Key parameters used:
     - Model: `gpt2`
     - Epochs: 1
     - Batch Size: 16
     - Learning Rate: 1e-5
     - Gradient Accumulation Steps: 4
     - Evaluation Loss: ~3.53
     - Perplexity: ~34.16

4. **Save the Model**:
   - The fine-tuned model is saved to `./my_finetuned_gpt2` and compressed as `model.zip` for easy distribution.

## Experimentation and Challenges
The fine-tuning process involved several experiments to optimize model performance:

- **Initial Attempt with DistilGPT-2**:
  - Selected for its lightweight architecture to reduce resource demands.
  - Tested with varying epochs:
    - **1 Epoch**: Perplexity ~36.68, Eval Loss ~3.546
    - **5 Epochs**: Perplexity ~37.35, Eval Loss ~3.620
    - **7 Epochs**: Perplexity ~40.52, Eval Loss ~3.702
  - Results were suboptimal, with generated text lacking coherence and relevance to movie plots, likely due to the model's limited capacity and small dataset size.

- **Switch to GPT-2**:
  - Moved to the full GPT-2 model for better performance.
  - Achieved a slightly improved perplexity of ~30 after 1 epoch, indicating better language modeling.
  - However, results still suggest room for improvement, possibly due to the dataset's size (34k plots) or the need for further hyperparameter tuning (e.g., more epochs, adjusted learning rate).

- **Insights**:
  - The relatively small dataset may limit the model's ability to capture diverse narrative patterns.
  - Increasing epochs with DistilGPT-2 led to overfitting, as evidenced by rising perplexity.
  - GPT-2 provided a better balance of capacity and performance, but further fine-tuning or a larger dataset could enhance results.

This project serves as a first step in fine-tuning language models for creative text generation, with plans to explore larger datasets or advanced models like GPT-3 for improved performance.

## Usage
1. **Local Usage**:
   - After setting up, run `streamlit run app.py`.
   - Enter a prompt (e.g., "In a world where dreams can be stolen,").
   - Adjust the max length slider (50–300 tokens).
   - Click "Generate" to view the output.

2. **Hosted Usage**:
   - Visit the Hugging Face Space link.
   - Follow the same steps as above in the web interface.

## Future Improvements
- Experiment with larger datasets or data augmentation to improve model robustness.
- Fine-tune with more epochs or try advanced models (e.g., GPT-Neo, LLaMA).
- Enhance the Streamlit UI with additional features like genre selection or multiple output options.
- Optimize generation parameters for more creative and varied outputs.

## License
This project is licensed under the MIT License. See the `LICENSE` file for details.

## Acknowledgments
- [Hugging Face](https://huggingface.co/) for model hosting and Transformers library.
- [Kaggle](https://www.kaggle.com/) for the Wikipedia Movie Plots dataset.
- [Streamlit](https://streamlit.io/) for the intuitive frontend framework.