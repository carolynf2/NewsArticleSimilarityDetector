#!/usr/bin/env python3
"""
Article Similarity Finder - Compare articles to detect duplicate or related stories
using cosine similarity with local text processing
"""

import re
import math
import os
from collections import Counter
from typing import List, Dict, Tuple, Set

class ArticleSimilarityFinder:
    """
    A class to find similarity between articles using TF-IDF and cosine similarity.
    """
    
    def __init__(self):
        self.stop_words = self._load_stop_words()
    
    def _load_stop_words(self) -> Set[str]:
        """Load common English stop words."""
        return {
            'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
            'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
            'to', 'was', 'were', 'will', 'with', 'the', 'this', 'but', 'they',
            'have', 'had', 'what', 'said', 'each', 'which', 'she', 'do', 'how',
            'their', 'if', 'will', 'up', 'other', 'about', 'out', 'many', 'then',
            'them', 'these', 'so', 'some', 'her', 'would', 'make', 'like', 'into',
            'him', 'time', 'two', 'more', 'very', 'when', 'come', 'may', 'its',
            'over', 'think', 'also', 'your', 'work', 'life', 'only', 'can', 'still',
            'should', 'after', 'being', 'now', 'made', 'before', 'here', 'through',
            'when', 'where', 'much', 'go', 'me', 'back', 'with', 'well', 'were'
        }

    def preprocess_text(self, text: str) -> List[str]:
        """
        Preprocess text by cleaning, tokenizing, and removing stop words.
        
        Args:
            text (str): Raw text to preprocess
            
        Returns:
            List[str]: List of processed tokens
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits, keep only letters and spaces
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Tokenize by splitting on whitespace
        tokens = text.split()
        
        # Remove stop words and short tokens
        tokens = [token for token in tokens if token not in self.stop_words and len(token) > 2]
        
        return tokens
    
    def calculate_tf(self, tokens: List[str]) -> Dict[str, float]:
        """
        Calculate Term Frequency (TF) for tokens.
        
        Args:
            tokens (List[str]): List of tokens
            
        Returns:
            Dict[str, float]: Dictionary of token frequencies
        """
        token_count = len(tokens)
        if token_count == 0:
            return {}
        
        tf_dict = {}
        token_counter = Counter(tokens)
        
        for token, count in token_counter.items():
            tf_dict[token] = count / token_count
        
        return tf_dict
    
    def calculate_idf(self, documents: List[List[str]]) -> Dict[str, float]:
        """
        Calculate Inverse Document Frequency (IDF) for all tokens across documents.
        
        Args:
            documents (List[List[str]]): List of tokenized documents
            
        Returns:
            Dict[str, float]: Dictionary of IDF values
        """
        total_documents = len(documents)
        if total_documents == 0:
            return {}
        
        # Get all unique tokens
        all_tokens = set()
        for doc in documents:
            all_tokens.update(doc)
        
        idf_dict = {}
        for token in all_tokens:
            # Count documents containing the token
            containing_docs = sum(1 for doc in documents if token in doc)
            # Calculate IDF with better smoothing to avoid zero values
            # Use log((total_documents + 1) / (containing_docs + 0.5)) + 1
            idf_dict[token] = math.log((total_documents + 1) / (containing_docs + 0.5)) + 1
        
        return idf_dict
    
    def calculate_tfidf(self, tf_dict: Dict[str, float], idf_dict: Dict[str, float]) -> Dict[str, float]:
        """
        Calculate TF-IDF scores.
        
        Args:
            tf_dict (Dict[str, float]): Term frequency dictionary
            idf_dict (Dict[str, float]): Inverse document frequency dictionary
            
        Returns:
            Dict[str, float]: TF-IDF scores
        """
        tfidf_dict = {}
        for token, tf_value in tf_dict.items():
            idf_value = idf_dict.get(token, 0)
            tfidf_dict[token] = tf_value * idf_value
        
        return tfidf_dict
    
    def cosine_similarity(self, vec1: Dict[str, float], vec2: Dict[str, float]) -> float:
        """
        Calculate cosine similarity between two TF-IDF vectors.
        
        Args:
            vec1 (Dict[str, float]): First TF-IDF vector
            vec2 (Dict[str, float]): Second TF-IDF vector
            
        Returns:
            float: Cosine similarity score (0 to 1)
        """
        # Get all unique tokens from both vectors
        all_tokens = set(vec1.keys()) | set(vec2.keys())
        
        if not all_tokens:
            return 0.0
        
        # Calculate dot product
        dot_product = sum(vec1.get(token, 0) * vec2.get(token, 0) for token in all_tokens)
        
        # Calculate magnitudes
        magnitude1 = math.sqrt(sum(value**2 for value in vec1.values()))
        magnitude2 = math.sqrt(sum(value**2 for value in vec2.values()))
        
        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0
        
        return dot_product / (magnitude1 * magnitude2)
    
    def compare_articles(self, article1: str, article2: str) -> Dict[str, float]:
        """
        Compare two articles and return similarity metrics.
        
        Args:
            article1 (str): First article text
            article2 (str): Second article text
            
        Returns:
            Dict[str, float]: Similarity metrics
        """
        # Preprocess both articles
        tokens1 = self.preprocess_text(article1)
        tokens2 = self.preprocess_text(article2)
        
        if not tokens1 or not tokens2:
            return {'cosine_similarity': 0.0, 'common_words': 0, 'total_unique_words': 0}
        
        # Calculate TF for both articles
        tf1 = self.calculate_tf(tokens1)
        tf2 = self.calculate_tf(tokens2)
        
        # Calculate IDF using both documents
        documents = [tokens1, tokens2]
        idf = self.calculate_idf(documents)
        
        # Calculate TF-IDF for both articles
        tfidf1 = self.calculate_tfidf(tf1, idf)
        tfidf2 = self.calculate_tfidf(tf2, idf)
        
        # Calculate cosine similarity
        similarity = self.cosine_similarity(tfidf1, tfidf2)
        
        # Additional metrics
        set1 = set(tokens1)
        set2 = set(tokens2)
        common_words = len(set1 & set2)
        total_unique_words = len(set1 | set2)
        
        return {
            'cosine_similarity': similarity,
            'common_words': common_words,
            'total_unique_words': total_unique_words,
            'jaccard_similarity': common_words / total_unique_words if total_unique_words > 0 else 0.0
        }
    
    def load_article_from_file(self, file_path: str) -> str:
        """
        Load article content from a text file.
        
        Args:
            file_path (str): Path to the text file
            
        Returns:
            str: Article content or empty string if error
        """
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File '{file_path}' not found.")
            
            if not file_path.lower().endswith('.txt'):
                raise ValueError("Please provide a .txt file.")
            
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read().strip()
            
            if not content:
                raise ValueError("File is empty.")
            
            return content
            
        except Exception as e:
            print(f"Error loading file {file_path}: {str(e)}")
            return ""
    
    def classify_similarity(self, similarity_score: float) -> str:
        """
        Classify similarity score into categories.
        
        Args:
            similarity_score (float): Cosine similarity score
            
        Returns:
            str: Similarity classification
        """
        if similarity_score >= 0.8:
            return "Very High (Likely duplicate)"
        elif similarity_score >= 0.6:
            return "High (Closely related)"
        elif similarity_score >= 0.4:
            return "Medium (Somewhat related)"
        elif similarity_score >= 0.2:
            return "Low (Slightly related)"
        else:
            return "Very Low (Unrelated)"

def main():
    """Main function to run the article similarity finder."""
    finder = ArticleSimilarityFinder()
    
    print("=== Article Similarity Finder ===")
    print("Choose an option:")
    print("1. Compare two text inputs")
    print("2. Compare two .txt files")
    print("3. Quit")
    print()
    
    while True:
        choice = input("Enter your choice (1-3): ").strip()
        
        if choice == '1':
            compare_text_mode(finder)
        elif choice == '2':
            compare_files_mode(finder)
        elif choice in ['3', 'quit', 'exit', 'q']:
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.\n")

def compare_text_mode(finder):
    """Interactive mode for comparing text inputs."""
    print("\n=== Text Comparison Mode ===")
    print("Enter two articles to compare (or 'back' to return to main menu):\n")
    
    while True:
        print("Enter first article:")
        article1 = input("Article 1: ").strip()
        
        if article1.lower() in ['back', 'b']:
            print()
            return
        
        if not article1:
            print("Please enter some text for the first article.\n")
            continue
        
        print("Enter second article:")
        article2 = input("Article 2: ").strip()
        
        if article2.lower() in ['back', 'b']:
            print()
            return
        
        if not article2:
            print("Please enter some text for the second article.\n")
            continue
        
        # Compare articles
        results = finder.compare_articles(article1, article2)
        
        print(f"\n=== Similarity Analysis Results ===")
        print(f"Cosine Similarity: {results['cosine_similarity']:.3f}")
        print(f"Classification: {finder.classify_similarity(results['cosine_similarity'])}")
        print(f"Common Words: {results['common_words']}")
        print(f"Total Unique Words: {results['total_unique_words']}")
        print(f"Jaccard Similarity: {results['jaccard_similarity']:.3f}")
        print("-" * 50)
        print()

def compare_files_mode(finder):
    """Interactive mode for comparing .txt files."""
    print("\n=== File Comparison Mode ===")
    print("Enter paths to two .txt files (or 'back' to return to main menu):\n")
    
    while True:
        file1 = input("First file path: ").strip()
        
        if file1.lower() in ['back', 'b']:
            print()
            return
        
        if not file1:
            print("Please enter a file path.\n")
            continue
        
        article1 = finder.load_article_from_file(file1)
        if not article1:
            continue
        
        file2 = input("Second file path: ").strip()
        
        if file2.lower() in ['back', 'b']:
            print()
            return
        
        if not file2:
            print("Please enter a file path.\n")
            continue
        
        article2 = finder.load_article_from_file(file2)
        if not article2:
            continue
        
        # Compare articles
        results = finder.compare_articles(article1, article2)
        
        print(f"\n=== File Similarity Analysis Results ===")
        print(f"File 1: {file1}")
        print(f"File 2: {file2}")
        print(f"Cosine Similarity: {results['cosine_similarity']:.3f}")
        print(f"Classification: {finder.classify_similarity(results['cosine_similarity'])}")
        print(f"Common Words: {results['common_words']}")
        print(f"Total Unique Words: {results['total_unique_words']}")
        print(f"Jaccard Similarity: {results['jaccard_similarity']:.3f}")
        print("-" * 60)
        print()

if __name__ == "__main__":
    main()