# NewsArticleSimilarityDetector

Here's what the program includes:

  Key Features:
  
  - TF-IDF Vectorization - Converts articles to numerical vectors using Term Frequency-Inverse Document Frequency
  - 
  - Cosine Similarity - Calculates similarity between article vectors (0.0 to 1.0 scale)
  - 
  - Text Preprocessing - Removes stop words, punctuation, and normalizes text
  - 
  - Multiple Similarity Metrics - Cosine similarity, Jaccard similarity, common word count
  - 
  - Smart Classification - Categorizes similarity scores (Very High/High/Medium/Low/Very Low)

  Two Comparison Modes:
  
  1. Text Input Mode - Compare articles by typing or pasting text
     
  3. File Mode - Compare .txt files containing articles

  Similarity Classifications:
  
  - ≥0.8: Very High (Likely duplicate)
    
  - ≥0.6: High (Closely related)
    
  - ≥0.4: Medium (Somewhat related)
  
  - ≥0.2: Low (Slightly related)

  - <0.2: Very Low (Unrelated)
