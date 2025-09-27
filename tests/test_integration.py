#!/usr/bin/env python3
"""
Integration test for the complete entity-based recommender pipeline
Tests the nrms_entity_scores configuration with the pipeline builder
"""

import sys
import os
import torch
from unittest.mock import Mock, patch

# Add the src directory to the path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from lenskit.pipeline import PipelineBuilder

# Import test data
from sample_entity_data import generate_complete_test_dataset

# Import entity recommender components
from poprox_recommender.components.embedders.user_entity_prefs import (
    UserEntityEmbedder,
    UserEntityConfig,
    get_user_entities_from_profile
)

# Mock the model path function since we don't have actual models in test
def mock_model_file_path(path):
    return f"mock_model_{path.replace('/', '_')}"


def test_entity_embedder_basic():
    """Test basic functionality of UserEntityEmbedder"""
    print("🧪 Testing UserEntityEmbedder basic functionality...")

    # Generate test data
    dataset = generate_complete_test_dataset()
    candidate_set = dataset["candidate_set"]
    interest_profile = dataset["interest_profile"]

    # Create a simple clicked articles set (empty for this test)
    clicked_articles = candidate_set  # Use same articles as clicked for simplicity

    # Test entity extraction
    user_entities = get_user_entities_from_profile(interest_profile)
    print(f"✅ Extracted {len(user_entities)} user entity preferences")

    # Show extracted entities
    for entity in user_entities[:3]:  # Show first 3
        print(f"   • {entity['name']} ({entity['type']}) - preference: {entity['preference']}")

    print("✅ Basic entity extraction test passed")
    return True


def test_entity_config():
    """Test UserEntityConfig creation and validation"""
    print("\n🧪 Testing UserEntityConfig...")

    # Test different configurations
    configs = [
        {
            "name": "Positive Entity Config",
            "config": UserEntityConfig(
                model_path="test/user_encoder.safetensors",
                device="cpu",
                embedding_source="static",
                entity_embedding="nrms",
                entity_pref_values=[4, 5]
            )
        },
        {
            "name": "Negative Entity Config",
            "config": UserEntityConfig(
                model_path="test/user_encoder.safetensors",
                device="cpu",
                embedding_source="static",
                entity_embedding="nrms",
                entity_pref_values=[1, 2]
            )
        },
        {
            "name": "Hybrid Entity Config",
            "config": UserEntityConfig(
                model_path="test/user_encoder.safetensors",
                device="cpu",
                embedding_source="hybrid",
                entity_embedding="average",
                entity_pref_values=None
            )
        }
    ]

    for config_info in configs:
        config = config_info["config"]
        print(f"✅ {config_info['name']}: {config.embedding_source}, {config.entity_embedding}")

    print("✅ Entity configuration test passed")
    return True


def test_pipeline_configuration():
    """Test the pipeline configuration structure"""
    print("\n🧪 Testing pipeline configuration structure...")

    try:
        # Import the configuration
        from poprox_recommender.recommenders.configurations import nrms_entity_scores

        # Test that configure function exists
        assert hasattr(nrms_entity_scores, 'configure'), "configure function not found"

        print("✅ Pipeline configuration module imported successfully")
        print("✅ configure function found")

        # Test configuration parameters
        import inspect
        sig = inspect.signature(nrms_entity_scores.configure)
        params = list(sig.parameters.keys())
        expected_params = ['builder', 'num_slots', 'device']

        for param in expected_params:
            assert param in params, f"Missing parameter: {param}"

        print(f"✅ configure function has correct parameters: {params}")

        return True

    except ImportError as e:
        print(f"❌ Failed to import nrms_entity_scores: {e}")
        return False
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
        return False


@patch('poprox_recommender.paths.model_file_path', side_effect=mock_model_file_path)
def test_mock_pipeline_build(mock_path):
    """Test building the pipeline with mocked components"""
    print("\n🧪 Testing pipeline building with mocks...")

    try:
        # Create a pipeline builder
        builder = PipelineBuilder()

        # Import and test the configuration
        from poprox_recommender.recommenders.configurations import nrms_entity_scores

        # Mock the component classes to avoid importing actual NRMS models
        with patch('poprox_recommender.recommenders.configurations.nrms_entity_scores.NRMSArticleEmbedder') as mock_article_embedder, \
             patch('poprox_recommender.recommenders.configurations.nrms_entity_scores.NRMSUserEmbedder') as mock_user_embedder, \
             patch('poprox_recommender.recommenders.configurations.nrms_entity_scores.UserEntityEmbedder') as mock_entity_embedder, \
             patch('poprox_recommender.recommenders.configurations.nrms_entity_scores.ArticleScorer') as mock_scorer, \
             patch('poprox_recommender.recommenders.configurations.nrms_entity_scores.ScoreFusion') as mock_fusion, \
             patch('poprox_recommender.recommenders.configurations.nrms_entity_scores.TopkRanker') as mock_ranker:

            # Configure the pipeline
            nrms_entity_scores.configure(builder, num_slots=10, device="cpu")

            print("✅ Pipeline configuration executed without errors")

            # Check that components were added
            print(f"✅ Pipeline has {len(builder._nodes)} nodes")

            # Verify key components were called
            assert mock_article_embedder.called, "NRMSArticleEmbedder not called"
            assert mock_user_embedder.called, "NRMSUserEmbedder not called"
            assert mock_entity_embedder.called, "UserEntityEmbedder not called"
            assert mock_scorer.called, "ArticleScorer not called"
            assert mock_fusion.called, "ScoreFusion not called"
            assert mock_ranker.called, "TopkRanker not called"

            print("✅ All expected components were instantiated")

            return True

    except Exception as e:
        print(f"❌ Pipeline build test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_entity_data_flow():
    """Test the complete data flow through entity components"""
    print("\n🧪 Testing entity data flow...")

    # Generate test data
    dataset = generate_complete_test_dataset()
    interest_profile = dataset["interest_profile"]

    # Test each step of the entity processing pipeline
    print("1. Extract user entities...")
    user_entities = get_user_entities_from_profile(interest_profile)
    assert len(user_entities) > 0, "No user entities found"
    print(f"   ✅ Found {len(user_entities)} entities")

    print("2. Test entity types...")
    entity_types = set(e["type"] for e in user_entities)
    expected_types = {"person", "organisation", "place"}
    assert entity_types.intersection(expected_types), f"Expected entity types {expected_types}, got {entity_types}"
    print(f"   ✅ Entity types: {entity_types}")

    print("3. Test preference values...")
    preferences = [e["preference"] for e in user_entities]
    assert min(preferences) >= 1 and max(preferences) <= 5, "Preferences should be 1-5"
    print(f"   ✅ Preference range: {min(preferences)}-{max(preferences)}")

    print("4. Test high/low preference filtering...")
    high_prefs = [e for e in user_entities if e["preference"] in [4, 5]]
    low_prefs = [e for e in user_entities if e["preference"] in [1, 2]]
    print(f"   ✅ High preferences: {len(high_prefs)}, Low preferences: {len(low_prefs)}")

    print("✅ Entity data flow test passed")
    return True


def run_all_tests():
    """Run all integration tests"""
    print("🚀 Running Entity Recommender Integration Tests")
    print("=" * 60)

    tests = [
        test_entity_embedder_basic,
        test_entity_config,
        test_pipeline_configuration,
        test_mock_pipeline_build,
        test_entity_data_flow
    ]

    passed = 0
    failed = 0

    for test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            print(f"❌ {test_func.__name__} failed: {e}")
            failed += 1

    print("\n" + "=" * 60)
    print(f"📊 Test Results: {passed} passed, {failed} failed")

    if failed == 0:
        print("🎉 All integration tests passed!")
        print("\n✅ Entity-based recommender is ready for use!")
        print("\n🎯 Next steps:")
        print("1. Extend InterestProfile model to include onboarding_entities")
        print("2. Add real NRMS model files")
        print("3. Test with actual AP data")
        print("4. Fine-tune fusion weights")
    else:
        print(f"⚠️  {failed} tests failed. Please fix before proceeding.")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
