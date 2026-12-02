"""
Feature engineering module for symptoms checker project.
Creates feature vectors and training matrices for ML model training.
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Any


class FeatureEngineer:
    """
    Handles feature vector creation and training matrix preparation.
    Converts symptom data into numerical representations for ML models.
    """
    
    def __init__(self, artifacts_dir: str = "artifacts"):
        """
        Initialize the feature engineer with artifact paths.
        
        Args:
            artifacts_dir: Directory containing JSON artifacts
        """
        self.artifacts_dir = Path(artifacts_dir)
        self.vocab_path = self.artifacts_dir / "symptom_vocab.json"
        self.disease_symptom_path = self.artifacts_dir / "disease_symptom_map.json"
        
        # Load vocabulary and disease mappings
        self.symptom_vocab = self._load_vocabulary()
        self.disease_symptom_map = self._load_disease_symptom_map()
        
        # Create lookup dictionaries for efficient indexing
        self.symptom_to_idx = {symptom: idx for idx, symptom in enumerate(self.symptom_vocab)}
        self.disease_to_idx = {disease: idx for idx, disease in enumerate(self.disease_symptom_map.keys())}
        
        print(f"✓ Loaded {len(self.symptom_vocab)} symptoms and {len(self.disease_symptom_map)} diseases")
    
    def _load_vocabulary(self) -> List[str]:
        """
        Load symptom vocabulary from JSON file.
        
        Returns:
            List of canonical symptom strings
            
        Raises:
            FileNotFoundError: If vocabulary file doesn't exist
        """
        if not self.vocab_path.exists():
            raise FileNotFoundError(f"Symptom vocabulary not found: {self.vocab_path}")
        
        with open(self.vocab_path, 'r', encoding='utf-8') as f:
            vocab = json.load(f)
        
        if not isinstance(vocab, list) or len(vocab) == 0:
            raise ValueError("Vocabulary must be a non-empty list of strings")
        
        return vocab
    
    def _load_disease_symptom_map(self) -> Dict[str, List[str]]:
        """
        Load disease-symptom mapping from JSON file.
        
        Returns:
            Dictionary mapping diseases to lists of symptoms
            
        Raises:
            FileNotFoundError: If mapping file doesn't exist
        """
        if not self.disease_symptom_path.exists():
            raise FileNotFoundError(f"Disease-symptom mapping not found: {self.disease_symptom_path}")
        
        with open(self.disease_symptom_path, 'r', encoding='utf-8') as f:
            mapping = json.load(f)
        
        if not isinstance(mapping, dict) or len(mapping) == 0:
            raise ValueError("Disease-symptom mapping must be a non-empty dictionary")
        
        return mapping
    
    def build_feature_vector(self, symptoms: List[str]) -> np.ndarray:
        """
        Build binary feature vector from list of symptoms.
        
        Args:
            symptoms: List of symptom strings
            
        Returns:
            Binary numpy array of length |vocab| (1 where symptom exists, 0 otherwise)
        """
        if not symptoms:
            return np.zeros(len(self.symptom_vocab), dtype=np.int8)
        
        # Initialize binary vector
        feature_vector = np.zeros(len(self.symptom_vocab), dtype=np.int8)
        
        # Set 1 for each symptom that exists in vocabulary
        for symptom in symptoms:
            if symptom in self.symptom_to_idx:
                feature_vector[self.symptom_to_idx[symptom]] = 1
        
        return feature_vector
    
    def build_training_matrices(self, dataset_path: str = "dataset.csv",
                                deduplicate: bool = False) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
        """
        Build training matrices X and y from the rows of dataset.csv.

        Args:
            dataset_path: Path to the raw dataset CSV
            deduplicate: If True, keep only one copy of each identical (symptoms, disease) row

        Returns:
            Tuple of (X, y, vocab_list, diseases_list) where:
            - X: (N x V) binary matrix where each row is one dataset row's symptoms
            - y: (N,) array of disease indices (positions in diseases_list)
            - vocab_list: List of symptom vocabulary
            - diseases_list: List of disease names

        Raises:
            ValueError: If no diseases or symptoms are found
        """
        import pandas as pd
        from data_prep import normalize_text, expand_synonyms

        print("Building training matrices...")

        # Get diseases and symptoms lists
        diseases_list = list(self.disease_symptom_map.keys())
        vocab_list = self.symptom_vocab.copy()

        # Sanity checks
        if len(diseases_list) == 0:
            raise ValueError("No diseases found in disease-symptom mapping")
        if len(vocab_list) == 0:
            raise ValueError("No symptoms found in vocabulary")

        dataset_df = pd.read_csv(dataset_path)
        symptom_cols = [col for col in dataset_df.columns if col.startswith('Symptom_')]

        # Build one feature row and one label per dataset row
        rows = []
        labels = []
        for _, row in dataset_df.iterrows():
            disease = normalize_text(row['Disease'])
            if disease not in self.disease_to_idx:
                continue

            symptoms = []
            for col in symptom_cols:
                symptoms.extend(expand_synonyms(row[col]))

            rows.append(self.build_feature_vector(symptoms))
            labels.append(self.disease_to_idx[disease])

        X = np.array(rows, dtype=np.int8)
        y = np.array(labels, dtype=np.int64)

        # Additional sanity checks
        if X.sum() == 0:
            raise ValueError("Training matrix X is empty - no symptom-disease relationships found")

        if deduplicate:
            unique_rows = np.unique(np.column_stack([X, y]), axis=0)
            X = unique_rows[:, :-1].astype(np.int8)
            y = unique_rows[:, -1]

        print(f"✓ Built training matrices: X shape {X.shape}, y shape {y.shape}")
        print(f"✓ y covers {len(np.unique(y))} of {len(diseases_list)} diseases")

        return X, y, vocab_list, diseases_list
    
    def save_meta_artifacts(self, vocab_list: List[str], diseases_list: List[str]) -> None:
        """
        Save metadata artifacts including vocabulary, diseases, and configuration.
        
        Args:
            vocab_list: List of symptom vocabulary
            diseases_list: List of disease names
        """
        print("Saving meta artifacts...")
        
        # Create metadata dictionary
        meta_data = {
            "vocab": vocab_list,
            "diseases": diseases_list,
            "version": "v1",
            "threshold": 0.3,
            "severity_thresholds": {
                "low": 0.0,
                "medium": 0.3,
                "high": 0.6,
                "critical": 0.8
            },
            "stats": {
                "num_symptoms": len(vocab_list),
                "num_diseases": len(diseases_list),
                "total_symptom_disease_pairs": sum(len(symptoms) for symptoms in self.disease_symptom_map.values())
            }
        }
        
        # Save to artifacts directory
        meta_path = self.artifacts_dir / "meta.json"
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta_data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Saved meta artifacts: {meta_path}")
    
    def get_feature_stats(self, X: np.ndarray, Y: np.ndarray) -> Dict[str, Any]:
        """
        Get statistics about the feature matrices.
        
        Args:
            X: Feature matrix
            Y: Label matrix
            
        Returns:
            Dictionary containing various statistics
        """
        stats = {
            "matrix_shapes": {
                "X": list(X.shape),
                "Y": list(Y.shape)
            },
            "sparsity": {
                "X_density": float(X.sum() / X.size)
            },
            "symptoms_per_disease": {
                "mean": float(X.sum(axis=1).mean()),
                "min": int(X.sum(axis=1).min()),
                "max": int(X.sum(axis=1).max()),
                "std": float(X.sum(axis=1).std())
            },
            "diseases_per_symptom": {
                "mean": float(X.sum(axis=0).mean()),
                "min": int(X.sum(axis=0).min()),
                "max": int(X.sum(axis=0).max()),
                "std": float(X.sum(axis=0).std())
            }
        }
        
        return stats


def create_feature_engineer(artifacts_dir: str = "artifacts") -> FeatureEngineer:
    """
    Create and return a FeatureEngineer instance.
    
    Args:
        artifacts_dir: Directory containing JSON artifacts
        
    Returns:
        Configured FeatureEngineer instance
    """
    return FeatureEngineer(artifacts_dir)


def build_feature_vector(symptoms: List[str], artifacts_dir: str = "artifacts") -> np.ndarray:
    """
    Convenience function to build feature vector from symptoms.
    
    Args:
        symptoms: List of symptom strings
        artifacts_dir: Directory containing JSON artifacts
        
    Returns:
        Binary numpy array representing symptoms
    """
    engineer = create_feature_engineer(artifacts_dir)
    return engineer.build_feature_vector(symptoms)


def build_training_matrices(artifacts_dir: str = "artifacts", dataset_path: str = "dataset.csv",
                            deduplicate: bool = False) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """
    Convenience function to build training matrices.

    Args:
        artifacts_dir: Directory containing JSON artifacts
        dataset_path: Path to the raw dataset CSV
        deduplicate: If True, keep only one copy of each identical row

    Returns:
        Tuple of (X, y, vocab_list, diseases_list)
    """
    engineer = create_feature_engineer(artifacts_dir)
    return engineer.build_training_matrices(dataset_path, deduplicate)


if __name__ == "__main__":
    """
    Test examples demonstrating feature engineering functionality.
    """
    print("Testing Feature Engineer...")
    print("=" * 50)
    
    try:
        # Create feature engineer
        engineer = create_feature_engineer()
        
        # Test feature vector creation
        print("\nTesting feature vector creation:")
        print("-" * 30)
        
        test_symptoms = [
            ["fever", "headache"],
            ["stomach_pain", "nausea"],
            ["itching", "skin_rash"],
            [],  # Empty symptoms
            ["nonexistent_symptom"]  # Symptom not in vocab
        ]
        
        for i, symptoms in enumerate(test_symptoms, 1):
            vector = engineer.build_feature_vector(symptoms)
            print(f"{i}. Symptoms: {symptoms}")
            print(f"   Vector shape: {vector.shape}")
            print(f"   Vector sum: {vector.sum()}")
            print(f"   Non-zero indices: {np.where(vector == 1)[0].tolist()}")
            print()
        
        # Test training matrix creation
        print("Testing training matrix creation:")
        print("-" * 35)
        
        X, Y, vocab_list, diseases_list = engineer.build_training_matrices()
        
        print(f"X shape: {X.shape}")
        print(f"Y shape: {Y.shape}")
        print(f"Vocabulary size: {len(vocab_list)}")
        print(f"Number of diseases: {len(diseases_list)}")
        
        # Show some examples
        print(f"\nFirst 5 diseases: {diseases_list[:5]}")
        print(f"First 10 symptoms: {vocab_list[:10]}")
        
        # Show matrix statistics
        stats = engineer.get_feature_stats(X, Y)
        print(f"\nMatrix Statistics:")
        print(f"X density: {stats['sparsity']['X_density']:.3f}")
        print(f"Mean symptoms per row: {stats['symptoms_per_disease']['mean']:.2f}")
        print(f"Mean diseases per symptom: {stats['diseases_per_symptom']['mean']:.2f}")
        
        # Save meta artifacts
        engineer.save_meta_artifacts(vocab_list, diseases_list)
        
        # Verify saved artifacts
        meta_path = Path("artifacts/meta.json")
        if meta_path.exists():
            with open(meta_path, 'r') as f:
                meta_data = json.load(f)
            print(f"\n✓ Meta artifacts saved successfully")
            print(f"Version: {meta_data['version']}")
            print(f"Threshold: {meta_data['threshold']}")
            print(f"Severity thresholds: {meta_data['severity_thresholds']}")
        
        print("\n✓ All feature engineering tests completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during testing: {str(e)}")
        raise
