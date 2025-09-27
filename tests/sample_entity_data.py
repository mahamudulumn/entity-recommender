#!/usr/bin/env python3
"""
Sample data generator for testing entity-based recommender
Creates realistic test data that matches the actual AP data structure
"""

import json
from uuid import uuid4
from datetime import datetime, timezone
from typing import List, Dict

from poprox_concepts import Article, Entity, Mention, CandidateSet, InterestProfile
from poprox_concepts.domain.account import AccountInterest


def create_realistic_entity_data():
    """Create realistic entity data similar to AP data structure"""

    # Sample entities from different categories (similar to AP data)
    sample_entities = {
        # People
        "people": [
            {"name": "Joe Biden", "type": "person", "external_id": "biden_joe_person", "relevance": 95},
            {"name": "Donald Trump", "type": "person", "external_id": "trump_donald_person", "relevance": 90},
            {"name": "Elon Musk", "type": "person", "external_id": "musk_elon_person", "relevance": 85},
            {"name": "Taylor Swift", "type": "person", "external_id": "swift_taylor_person", "relevance": 80},
            {"name": "Vladimir Putin", "type": "person", "external_id": "putin_vladimir_person", "relevance": 88}
        ],

        # Organizations
        "organisations": [
            {"name": "Apple Inc", "type": "organisation", "external_id": "apple_inc_org", "relevance": 92},
            {"name": "Microsoft", "type": "organisation", "external_id": "microsoft_org", "relevance": 88},
            {"name": "FIFA", "type": "organisation", "external_id": "fifa_org", "relevance": 85},
            {"name": "United Nations", "type": "organisation", "external_id": "un_org", "relevance": 90},
            {"name": "Tesla", "type": "organisation", "external_id": "tesla_org", "relevance": 83}
        ],

        # Places
        "places": [
            {"name": "United States", "type": "place", "external_id": "usa_place", "relevance": 95},
            {"name": "China", "type": "place", "external_id": "china_place", "relevance": 90},
            {"name": "Ukraine", "type": "place", "external_id": "ukraine_place", "relevance": 92},
            {"name": "California", "type": "place", "external_id": "california_place", "relevance": 78},
            {"name": "Switzerland", "type": "place", "external_id": "switzerland_place", "relevance": 70}
        ]
    }

    return sample_entities


def create_entity_objects(entity_data: Dict) -> Dict[str, List[Entity]]:
    """Convert entity data to Entity objects"""
    entities = {}

    for category, entity_list in entity_data.items():
        entities[category] = []
        for entity_info in entity_list:
            entity = Entity(
                entity_id=uuid4(),
                external_id=entity_info["external_id"],
                name=entity_info["name"],
                entity_type=entity_info["type"],
                source="http://cv.ap.org/id/",
                raw_data={
                    "relevance": entity_info["relevance"],
                    "creator": "Machine",
                    "scheme": "http://cv.ap.org/id/"
                }
            )
            entities[category].append(entity)

    return entities


def create_mention(entity: Entity, relevance: float = None) -> Mention:
    """Create a mention for an entity"""
    return Mention(
        mention_id=uuid4(),
        source="AP-Machine",
        relevance=relevance or entity.raw_data.get("relevance", 50),
        entity=entity
    )


def create_sample_articles(entities: Dict[str, List[Entity]]) -> List[Article]:
    """Create sample articles with entity mentions"""

    all_entities = {}
    for category, entity_list in entities.items():
        for entity in entity_list:
            all_entities[entity.name] = entity

    # Sample article scenarios
    article_scenarios = [
        {
            "headline": "Biden announces new economic policy for United States",
            "entities": ["Joe Biden", "United States"],
            "body": "President Joe Biden announced a new economic policy aimed at strengthening the United States economy. The policy focuses on infrastructure investment and job creation."
        },
        {
            "headline": "Apple reports record quarterly earnings",
            "entities": ["Apple Inc", "Elon Musk"],
            "body": "Apple Inc reported record-breaking quarterly earnings, with CEO Tim Cook praising the company's innovation. Industry analysts compare Apple's success to other tech leaders like Elon Musk's ventures."
        },
        {
            "headline": "FIFA announces World Cup reforms",
            "entities": ["FIFA", "Switzerland"],
            "body": "FIFA, headquartered in Switzerland, announced major reforms to the World Cup tournament structure. The changes aim to increase global participation."
        },
        {
            "headline": "Tesla expands operations in California",
            "entities": ["Tesla", "Elon Musk", "California"],
            "body": "Tesla, led by CEO Elon Musk, announced plans to expand its manufacturing operations in California. The expansion will create thousands of new jobs."
        },
        {
            "headline": "United Nations addresses Ukraine crisis",
            "entities": ["United Nations", "Ukraine", "Vladimir Putin"],
            "body": "The United Nations Security Council met to discuss the ongoing crisis in Ukraine. Tensions remain high amid concerns about Vladimir Putin's policies."
        },
        {
            "headline": "Microsoft partners with tech companies",
            "entities": ["Microsoft", "Apple Inc"],
            "body": "Microsoft announced new partnerships with various tech companies including Apple Inc. The collaboration aims to improve cross-platform compatibility."
        },
        {
            "headline": "Taylor Swift concert tour across United States",
            "entities": ["Taylor Swift", "United States", "California"],
            "body": "Pop superstar Taylor Swift announced a major concert tour across the United States, with multiple shows planned in California and other states."
        },
        {
            "headline": "China and United States trade discussions",
            "entities": ["China", "United States", "Joe Biden"],
            "body": "Trade discussions between China and the United States continue under President Joe Biden's administration. Both countries seek mutually beneficial agreements."
        }
    ]

    articles = []
    for scenario in article_scenarios:
        # Create mentions for entities mentioned in this article
        mentions = []
        for entity_name in scenario["entities"]:
            if entity_name in all_entities:
                entity = all_entities[entity_name]
                mention = create_mention(entity)
                mentions.append(mention)

        # Create the article
        article = Article(
            article_id=uuid4(),
            headline=scenario["headline"],
            subhead=f"Breaking news about {', '.join(scenario['entities'])}",
            body=scenario["body"],
            url=f"https://apnews.com/article/{uuid4()}",
            preview_image_id=uuid4(),
            published_at=datetime.now(timezone.utc),
            mentions=mentions,
            source="AP",
            external_id=f"ap_{uuid4()}",
            raw_data={"test_article": True}
        )
        articles.append(article)

    return articles


def create_user_entity_preferences() -> List[Dict]:
    """Create sample user entity preferences"""
    return [
        # High interest entities
        {"name": "Joe Biden", "type": "person", "preference": 5},
        {"name": "Apple Inc", "type": "organisation", "preference": 5},
        {"name": "United States", "type": "place", "preference": 4},
        {"name": "Taylor Swift", "type": "person", "preference": 4},

        # Medium interest entities
        {"name": "Tesla", "type": "organisation", "preference": 3},
        {"name": "California", "type": "place", "preference": 3},
        {"name": "Elon Musk", "type": "person", "preference": 3},

        # Low interest entities
        {"name": "Donald Trump", "type": "person", "preference": 2},
        {"name": "Vladimir Putin", "type": "person", "preference": 1},
        {"name": "China", "type": "place", "preference": 2}
    ]


def create_interest_profile_with_entities(entity_preferences: List[Dict]) -> InterestProfile:
    """Create an InterestProfile with entity preferences"""

    # Create entity interests similar to topic interests
    onboarding_entities = []
    for pref in entity_preferences:
        entity_interest = AccountInterest(
            entity_id=uuid4(),
            entity_name=pref["name"],
            preference=pref["preference"]
        )
        # Add entity_type as an attribute (this would need to be added to the actual model)
        setattr(entity_interest, 'entity_type', pref["type"])
        onboarding_entities.append(entity_interest)

    # Create the interest profile
    profile = InterestProfile(
        profile_id=uuid4(),
        click_history=[],
        onboarding_topics=[]  # Keep empty for entity-only testing
    )

    # Add entity preferences (this would need to be added to the actual InterestProfile model)
    setattr(profile, 'onboarding_entities', onboarding_entities)

    return profile


def generate_complete_test_dataset():
    """Generate a complete dataset for testing"""
    print("📊 Generating complete entity recommender test dataset...")

    # Create entities
    entity_data = create_realistic_entity_data()
    entities = create_entity_objects(entity_data)

    # Create articles
    articles = create_sample_articles(entities)

    # Create user preferences
    user_preferences = create_user_entity_preferences()
    interest_profile = create_interest_profile_with_entities(user_preferences)

    # Create candidate set
    candidate_set = CandidateSet(articles=articles)

    dataset = {
        "entities": entities,
        "articles": articles,
        "user_preferences": user_preferences,
        "interest_profile": interest_profile,
        "candidate_set": candidate_set,
        "stats": {
            "total_entities": sum(len(ents) for ents in entities.values()),
            "total_articles": len(articles),
            "total_mentions": sum(len(article.mentions) for article in articles),
            "entity_preferences": len(user_preferences)
        }
    }

    # Print dataset statistics
    stats = dataset["stats"]
    print(f"✅ Generated test dataset:")
    print(f"   📊 {stats['total_entities']} entities across 3 types")
    print(f"   📰 {stats['total_articles']} articles")
    print(f"   🔗 {stats['total_mentions']} entity mentions")
    print(f"   👤 {stats['entity_preferences']} user entity preferences")

    # Show entity distribution
    for category, entity_list in entities.items():
        print(f"   • {len(entity_list)} {category}")

    # Show user preference distribution
    pref_counts = {}
    for pref in user_preferences:
        rating = pref["preference"]
        pref_counts[rating] = pref_counts.get(rating, 0) + 1

    print(f"   👤 User preferences: {dict(sorted(pref_counts.items(), reverse=True))}")

    return dataset


def save_test_data_to_json(dataset: Dict, filename: str = "entity_test_data.json"):
    """Save test data to JSON file for inspection"""

    # Convert objects to serializable format
    serializable_data = {
        "articles": [
            {
                "headline": article.headline,
                "subhead": article.subhead,
                "body": article.body,
                "mentions": [
                    {
                        "entity_name": mention.entity.name,
                        "entity_type": mention.entity.entity_type,
                        "relevance": mention.relevance
                    }
                    for mention in article.mentions
                ]
            }
            for article in dataset["articles"]
        ],
        "user_preferences": dataset["user_preferences"],
        "stats": dataset["stats"]
    }

    with open(filename, 'w') as f:
        json.dump(serializable_data, f, indent=2)

    print(f"💾 Test data saved to {filename}")


if __name__ == "__main__":
    # Generate and display test dataset
    dataset = generate_complete_test_dataset()

    # Save to file for inspection
    save_test_data_to_json(dataset)

    print("\n🎯 Usage:")
    print("1. Import this module in your tests")
    print("2. Use generate_complete_test_dataset() to get test data")
    print("3. Test your entity recommender with realistic data")
    print("\n📝 Example:")
    print("   from sample_entity_data import generate_complete_test_dataset")
    print("   dataset = generate_complete_test_dataset()")
    print("   candidate_set = dataset['candidate_set']")
    print("   interest_profile = dataset['interest_profile']")
