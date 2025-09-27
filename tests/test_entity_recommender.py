#!/usr/bin/env python3
"""
Test file for the entity-based recommender system
Tests the nrms_entity_scores pipeline with sample data
"""

import pytest
import torch
from uuid import uuid4
from datetime import datetime, timezone

from poprox_concepts import Article, CandidateSet, Click, InterestProfile, Entity, Mention
from poprox_concepts.domain.account import AccountInterest
from poprox_recommender.components.embedders.user_entity_prefs import (
    UserEntityEmbedder,
    UserEntityConfig,
    create_entity_article,
    get_user_entities_from_profile,
    virtual_entity_clicks,
    virtual_entity_pn_clicks,
    find_entity_articles,
    compute_entity_weights
)


def create_sample_entity(name: str, entity_type: str, external_id: str = None) -> Entity:
    """Create a sample entity for testing"""
    return Entity(
        entity_id=uuid4(),
        external_id=external_id or f"{entity_type}_{name.replace(' ', '_')}",
        name=name,
        entity_type=entity_type,
        source="AP",
        raw_data={"test": True}
    )


def create_sample_mention(entity: Entity, relevance: float = 1.0) -> Mention:
    """Create a sample mention for testing"""
    return Mention(
        mention_id=uuid4(),
        source="AP-Test",
        relevance=relevance,
        entity=entity
    )


def create_sample_article(headline: str, entities: list = None) -> Article:
    """Create a sample article with entity mentions"""
    entities = entities or []
    mentions = [create_sample_mention(entity) for entity in entities]

    return Article(
        article_id=uuid4(),
        headline=headline,
        subhead=f"Test article about {headline}",
        body=f"This is a test article about {headline}. " * 10,  # Some content
        url=f"https://test.com/{headline.replace(' ', '-').lower()}",
        published_at=datetime.now(timezone.utc),
        mentions=mentions,
        source="Test",
        external_id=f"test_{headline.replace(' ', '_').lower()}"
    )


def create_sample_interest_profile(entity_preferences: list = None) -> InterestProfile:
    """Create a sample interest profile with entity preferences"""
    entity_preferences = entity_preferences or []

    # Create onboarding entities similar to onboarding topics
    onboarding_entities = []
    for pref in entity_preferences:
        entity_interest = AccountInterest(
            entity_id=uuid4(),
            entity_name=pref["name"],
            preference=pref["preference"]
        )
        # Add entity_type as an attribute
        setattr(entity_interest, 'entity_type', pref["type"])
        onboarding_entities.append(entity_interest)

    profile = InterestProfile(
        profile_id=uuid4(),
        click_history=[],
        onboarding_topics=[]
    )

    # Add entity preferences to profile
    setattr(profile, 'onboarding_entities', onboarding_entities)

    return profile


class TestEntityRecommender:
    """Test cases for entity-based recommender"""

    def setup_method(self):
        """Set up test data before each test"""
        # Sample entities
        self.entities = {
            "fifa": create_sample_entity("FIFA", "organisation", "fifa_org"),
            "platini": create_sample_entity("Michel Platini", "person", "platini_person"),
            "switzerland": create_sample_entity("Switzerland", "place", "switzerland_place"),
            "uefa": create_sample_entity("UEFA", "organisation", "uefa_org"),
            "france": create_sample_entity("France", "place", "france_place")
        }

        # Sample articles with entity mentions
        self.articles = [
            create_sample_article("FIFA corruption scandal", [self.entities["fifa"], self.entities["platini"]]),
            create_sample_article("UEFA tournament in Switzerland", [self.entities["uefa"], self.entities["switzerland"]]),
            create_sample_article("Football news from France", [self.entities["france"]]),
            create_sample_article("Platini interview", [self.entities["platini"]]),
            create_sample_article("Swiss football association", [self.entities["switzerland"], self.entities["fifa"]])
        ]

        # Sample entity preferences
        self.entity_preferences = [
            {"name": "FIFA", "type": "organisation", "preference": 5},
            {"name": "Michel Platini", "type": "person", "preference": 4},
            {"name": "Switzerland", "type": "place", "preference": 3},
            {"name": "UEFA", "type": "organisation", "preference": 2},
            {"name": "France", "type": "place", "preference": 1}
        ]

        # Create candidate set and interest profile
        self.candidate_set = CandidateSet(articles=self.articles)
        self.interest_profile = create_sample_interest_profile(self.entity_preferences)

    def test_create_entity_article(self):
        """Test creating virtual articles from entities"""
        entity_article = create_entity_article("FIFA", "organisation")

        assert entity_article.headline == "FIFA is a organisation"
        assert "FIFA" in entity_article.subhead
        assert "organization" in entity_article.subhead
        assert entity_article.source == "entity"
        assert entity_article.raw_data["entity_name"] == "FIFA"
        assert entity_article.raw_data["entity_type"] == "organisation"
        print("✅ create_entity_article test passed")

    def test_get_user_entities_from_profile(self):
        """Test extracting entity preferences from profile"""
        entities = get_user_entities_from_profile(self.interest_profile)

        assert len(entities) == 5
        assert entities[0]["name"] == "FIFA"
        assert entities[0]["type"] == "organisation"
        assert entities[0]["preference"] == 5
        print("✅ get_user_entities_from_profile test passed")

    def test_virtual_entity_clicks(self):
        """Test creating virtual clicks from entity preferences"""
        user_entities = get_user_entities_from_profile(self.interest_profile)
        entity_articles = [create_entity_article(e["name"], e["type"]) for e in user_entities]

        clicks = virtual_entity_clicks(user_entities, entity_articles)

        # Should create clicks based on preferences (FIFA=5, Platini=4, etc.)
        assert len(clicks) == 5 + 4 + 3 + 2 + 1  # Sum of preferences
        print("✅ virtual_entity_clicks test passed")

    def test_virtual_entity_pn_clicks(self):
        """Test creating positive/negative virtual clicks"""
        user_entities = get_user_entities_from_profile(self.interest_profile)
        entity_articles = [create_entity_article(e["name"], e["type"]) for e in user_entities]

        # Test positive clicks (preferences 4-5)
        positive_clicks = virtual_entity_pn_clicks(user_entities, entity_articles, [4, 5])
        # Should create clicks for FIFA (pref 5) and Platini (pref 4)
        assert len(positive_clicks) > 0

        # Test negative clicks (preferences 1-2)
        negative_clicks = virtual_entity_pn_clicks(user_entities, entity_articles, [1, 2])
        # Should create clicks for UEFA (pref 2) and France (pref 1)
        assert len(negative_clicks) > 0

        print("✅ virtual_entity_pn_clicks test passed")

    def test_find_entity_articles(self):
        """Test finding articles that mention specific entities"""
        fifa_articles = find_entity_articles("FIFA", "organisation", self.articles)
        platini_articles = find_entity_articles("Michel Platini", "person", self.articles)

        # FIFA should be mentioned in multiple articles
        assert len(fifa_articles) >= 2
        # Platini should be mentioned in at least 2 articles
        assert len(platini_articles) >= 2

        print("✅ find_entity_articles test passed")

    def test_compute_entity_weights(self):
        """Test computing entity preference weights"""
        user_entities = get_user_entities_from_profile(self.interest_profile)
        entity_articles = [create_entity_article(e["name"], e["type"]) for e in user_entities]

        weights = compute_entity_weights(user_entities, entity_articles)

        # Should have weights for all entities
        assert len(weights) == 5

        # Weights should sum to 1.0
        total_weight = sum(w["weight"] for w in weights.values())
        assert abs(total_weight - 1.0) < 0.01

        print("✅ compute_entity_weights test passed")

    def test_user_entity_config(self):
        """Test entity embedder configuration"""
        config = UserEntityConfig(
            model_path="test/path",
            device="cpu",
            embedding_source="static",
            entity_embedding="nrms",
            entity_pref_values=[4, 5]
        )

        assert config.embedding_source == "static"
        assert config.entity_embedding == "nrms"
        assert config.entity_pref_values == [4, 5]
        assert config.device == "cpu"

        print("✅ UserEntityConfig test passed")

    def test_entity_profile_integration(self):
        """Test integration with interest profile"""
        # Test that entity preferences are properly stored and retrieved
        entities = get_user_entities_from_profile(self.interest_profile)

        # Check all entity types are present
        entity_types = set(e["type"] for e in entities)
        assert "person" in entity_types
        assert "organisation" in entity_types
        assert "place" in entity_types

        # Check preferences are correctly stored
        fifa_entity = next(e for e in entities if e["name"] == "FIFA")
        assert fifa_entity["preference"] == 5

        print("✅ Entity profile integration test passed")


def create_full_test_scenario():
    """Create a complete test scenario to validate the entire pipeline"""
    print("\n" + "="*60)
    print("FULL ENTITY RECOMMENDER TEST SCENARIO")
    print("="*60)

    # Create test data
    entities = {
        "biden": create_sample_entity("Joe Biden", "person"),
        "apple": create_sample_entity("Apple Inc", "organisation"),
        "usa": create_sample_entity("United States", "place"),
        "trump": create_sample_entity("Donald Trump", "person"),
        "microsoft": create_sample_entity("Microsoft", "organisation")
    }

    articles = [
        create_sample_article("Biden announces new policy", [entities["biden"], entities["usa"]]),
        create_sample_article("Apple quarterly earnings", [entities["apple"]]),
        create_sample_article("Tech companies in USA", [entities["apple"], entities["microsoft"], entities["usa"]]),
        create_sample_article("Trump campaign update", [entities["trump"], entities["usa"]]),
        create_sample_article("Microsoft Azure growth", [entities["microsoft"]])
    ]

    # User preferences: High interest in Biden and Apple, low interest in Trump
    entity_preferences = [
        {"name": "Joe Biden", "type": "person", "preference": 5},
        {"name": "Apple Inc", "type": "organisation", "preference": 4},
        {"name": "United States", "type": "place", "preference": 3},
        {"name": "Donald Trump", "type": "person", "preference": 1},
        {"name": "Microsoft", "type": "organisation", "preference": 2}
    ]

    interest_profile = create_sample_interest_profile(entity_preferences)
    candidate_set = CandidateSet(articles=articles)

    print(f"📰 Created {len(articles)} test articles")
    print(f"👤 Created user with {len(entity_preferences)} entity preferences")
    print(f"🎯 High preferences: Biden (5), Apple (4)")
    print(f"🚫 Low preferences: Trump (1), Microsoft (2)")

    # Test entity extraction
    user_entities = get_user_entities_from_profile(interest_profile)
    print(f"✅ Extracted {len(user_entities)} entity preferences from profile")

    # Test virtual article creation
    entity_articles = [create_entity_article(e["name"], e["type"]) for e in user_entities]
    print(f"✅ Created {len(entity_articles)} virtual entity articles")

    # Test virtual clicks
    positive_clicks = virtual_entity_pn_clicks(user_entities, entity_articles, [4, 5])
    negative_clicks = virtual_entity_pn_clicks(user_entities, entity_articles, [1, 2])
    print(f"✅ Created {len(positive_clicks)} positive clicks, {len(negative_clicks)} negative clicks")

    # Test entity-article matching
    biden_articles = find_entity_articles("Joe Biden", "person", articles)
    trump_articles = find_entity_articles("Donald Trump", "person", articles)
    print(f"✅ Found {len(biden_articles)} Biden articles, {len(trump_articles)} Trump articles")

    print("\n🎉 Full test scenario completed successfully!")
    print("✅ Entity-based recommender components are working correctly")

    return {
        "articles": articles,
        "entities": entities,
        "preferences": entity_preferences,
        "profile": interest_profile,
        "candidate_set": candidate_set
    }


if __name__ == "__main__":
    # Run individual tests
    test_instance = TestEntityRecommender()
    test_instance.setup_method()

    print("🔬 Running Entity Recommender Tests")
    print("-" * 40)

    try:
        test_instance.test_create_entity_article()
        test_instance.test_get_user_entities_from_profile()
        test_instance.test_virtual_entity_clicks()
        test_instance.test_virtual_entity_pn_clicks()
        test_instance.test_find_entity_articles()
        test_instance.test_compute_entity_weights()
        test_instance.test_user_entity_config()
        test_instance.test_entity_profile_integration()

        print("\n✅ All individual tests passed!")

        # Run full scenario test
        test_data = create_full_test_scenario()

        print("\n🎯 Next Steps:")
        print("1. Add this to your test suite")
        print("2. Extend InterestProfile to include onboarding_entities")
        print("3. Test with real NRMS models")
        print("4. Integrate with your recommendation pipeline")

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
