from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4
from typing import Dict, List

import torch as th

from poprox_concepts import Article, CandidateSet, Click, InterestProfile
from poprox_recommender.components.embedders import NRMSArticleEmbedder, NRMSUserEmbedder, NRMSUserEmbedderConfig
from poprox_recommender.paths import model_file_path
from poprox_recommender.pytorch.decorators import torch_inference

# Entity type descriptions for creating virtual articles
ENTITY_TYPE_DESCRIPTIONS = {
    "person": "A person mentioned in news articles and media coverage",
    "organisation": "An organization featured in news reports and media coverage",
    "place": "A location mentioned in news articles and geographic coverage"
}


def create_entity_article(entity_name: str, entity_type: str) -> Article:
    """Create a virtual article for an entity using entity name + type"""
    description = ENTITY_TYPE_DESCRIPTIONS.get(entity_type, "An entity mentioned in news")
    headline = f"{entity_name} is a {entity_type}"
    subhead = f"{entity_name}: {description}"

    return Article(
        article_id=uuid4(),
        headline=headline,
        subhead=subhead,
        url=None,
        preview_image_id=None,
        published_at=datetime.now(timezone.utc),
        mentions=[],
        source="entity",
        external_id=f"{entity_type}:{entity_name}",
        raw_data={"entity_name": entity_name, "entity_type": entity_type},
    )


def get_user_entities_from_profile(interest_profile: InterestProfile) -> List[Dict[str, str]]:
    """Extract entity preferences from user interest profile"""
    entities = []

    # Extract entity preferences from onboarding_entities field
    if interest_profile.onboarding_entities:
        for entity_interest in interest_profile.onboarding_entities:
            entities.append({
                "name": entity_interest.entity_name,
                "type": entity_interest.entity_type or "unknown",
                "preference": entity_interest.preference or 1
            })

    return entities


def virtual_entity_clicks(user_entities: List[Dict[str, str]], entity_articles: List[Article]) -> List[Click]:
    """Create virtual clicks for user entity preferences"""
    entity_uuids_by_name = {
        article.raw_data["entity_name"]: article.article_id
        for article in entity_articles
        if article.raw_data and "entity_name" in article.raw_data
    }

    virtual_clicks = []
    for entity in user_entities:
        entity_name = entity["name"]
        preference = entity.get("preference", 1)

        if entity_name in entity_uuids_by_name:
            article_id = entity_uuids_by_name[entity_name]
            # Create multiple clicks based on preference (1-5 scale)
            virtual_clicks.extend([Click(article_id=article_id)] * preference)

    return virtual_clicks


def virtual_entity_pn_clicks(user_entities: List[Dict[str, str]],
                           entity_articles: List[Article],
                           preference_values: List[int]) -> List[Click]:
    """Create positive/negative virtual clicks for entity preferences"""
    entity_uuids_by_name = {
        article.raw_data["entity_name"]: article.article_id
        for article in entity_articles
        if article.raw_data and "entity_name" in article.raw_data
    }

    virtual_clicks = []
    for entity in user_entities:
        entity_name = entity["name"]
        preference = entity.get("preference", 1)

        if preference in preference_values:
            abs_pref = abs(preference - 3) + 1  # Convert to absolute preference strength
            if entity_name in entity_uuids_by_name:
                article_id = entity_uuids_by_name[entity_name]
                virtual_clicks.extend([Click(article_id=article_id)] * abs_pref)

    return virtual_clicks


def find_entity_articles(entity_name: str, entity_type: str, articles: List[Article]) -> List[Article]:
    """Find articles that mention a specific entity"""
    entity_articles = []
    for article in articles:
        # Check if entity is mentioned in this article
        for mention in article.mentions:
            if (mention.entity.name == entity_name and
                mention.entity.entity_type == entity_type):
                entity_articles.append(article)
                break
    return entity_articles


def compute_entity_weights(user_entities: List[Dict[str, str]], entity_articles: List[Article]) -> Dict:
    """Compute weights for entity preferences"""
    entity_uuids_by_name = {
        article.raw_data["entity_name"]: article.article_id
        for article in entity_articles
        if article.raw_data and "entity_name" in article.raw_data
    }

    entity_weights = {}
    total_preference = sum(entity.get("preference", 1) for entity in user_entities)

    for entity in user_entities:
        entity_name = entity["name"]
        preference = entity.get("preference", 1)

        if entity_name in entity_uuids_by_name:
            article_id = entity_uuids_by_name[entity_name]
            entity_weights[article_id] = {
                "entity_name": entity_name,
                "entity_type": entity["type"],
                "weight": preference / total_preference if total_preference > 0 else 0
            }

    return entity_weights


@dataclass
class UserEntityConfig(NRMSUserEmbedderConfig):
    """Configuration for entity-based user embedder"""
    embedding_source: str = "static"  # "static", "candidates", "clicked", "hybrid"
    entity_embedding: str = "nrms"    # "nrms" or "average"
    scorer_source: str = "ArticleScorer"
    entity_pref_values: List[int] = None  # For positive/negative preferences


class UserEntityEmbedder(NRMSUserEmbedder):
    """Entity-based user embedder similar to UserOnboardingEmbedder"""
    config: UserEntityConfig  # type: ignore

    article_embedder: NRMSArticleEmbedder
    embedded_entity_articles: CandidateSet = None

    def __init__(self, config: UserEntityConfig = None, **kwargs):
        super().__init__(config, **kwargs)
        self.article_embedder = NRMSArticleEmbedder(
            model_path=model_file_path("nrms-mind/news_encoder.safetensors"),
            device=self.config.device
        )

    @torch_inference
    def __call__(
        self,
        candidate_articles: CandidateSet,
        clicked_articles: CandidateSet,
        interest_profile: InterestProfile
    ) -> InterestProfile:
        # Get user entity preferences
        user_entities = get_user_entities_from_profile(interest_profile)

        if not user_entities:
            # No entity preferences, return original profile
            return interest_profile

        # Create virtual articles for user entities
        entity_articles = [
            create_entity_article(entity["name"], entity["type"])
            for entity in user_entities
        ]

        # Embed entity articles if not already done
        if self.embedded_entity_articles is None or len(entity_articles) != len(self.embedded_entity_articles.articles):
            self.embedded_entity_articles = self.article_embedder(CandidateSet(articles=entity_articles))

        # Create virtual clicks based on preferences
        if self.config.entity_pref_values is not None:
            entity_clicks = virtual_entity_pn_clicks(
                user_entities, entity_articles, self.config.entity_pref_values
            )
        else:
            entity_clicks = virtual_entity_clicks(user_entities, entity_articles)

        # Build embeddings from different sources
        embeddings_from_definitions = self.build_embeddings_from_definitions(entity_articles)
        embeddings_from_candidates = self.build_embeddings_from_articles(
            candidate_articles, entity_articles, user_entities
        )
        embeddings_from_clicked = self.build_embeddings_from_articles(
            clicked_articles, entity_articles, user_entities
        )

        # Select embedding source
        if self.config.embedding_source == "static":
            entity_embeddings_by_uuid = embeddings_from_definitions
        elif self.config.embedding_source == "candidates":
            entity_embeddings_by_uuid = {**embeddings_from_definitions, **embeddings_from_candidates}
        elif self.config.embedding_source == "clicked":
            entity_embeddings_by_uuid = {
                **embeddings_from_definitions,
                **embeddings_from_candidates,
                **embeddings_from_clicked,
            }
        elif self.config.embedding_source == "hybrid":
            all_entity_uuids = (
                set(embeddings_from_definitions) |
                set(embeddings_from_candidates) |
                set(embeddings_from_clicked)
            )
            entity_embeddings_by_uuid = {}
            for entity_uuid in all_entity_uuids:
                def_emb = embeddings_from_definitions.get(entity_uuid, th.zeros(768, device=self.config.device))
                cand_emb = embeddings_from_candidates.get(entity_uuid, th.zeros(768, device=self.config.device))
                clicked_emb = embeddings_from_clicked.get(entity_uuid, th.zeros(768, device=self.config.device))

                # Average embeddings with weights
                avg_emb = 0.5 * def_emb + 0.3 * cand_emb + 0.2 * clicked_emb
                entity_embeddings_by_uuid[entity_uuid] = avg_emb
        else:
            raise ValueError(f"Unknown embedding source: {self.config.embedding_source}")

        # Build article lookup
        click_lookup = self.build_article_lookup(clicked_articles)
        entity_lookup = {entity_uuid: emb for entity_uuid, emb in entity_embeddings_by_uuid.items()}

        # Select scoring source
        if self.config.scorer_source == "EntityArticleScorer":
            combined_click_history = interest_profile.click_history
            embedding_lookup = {**click_lookup}
        else:
            combined_click_history = entity_clicks
            embedding_lookup = {**entity_lookup}

        # Add padding for consistency
        if embedding_lookup:
            embedding_lookup["PADDED_NEWS"] = th.zeros(
                list(embedding_lookup.values())[0].size(), device=self.config.device
            )
        else:
            embedding_lookup["PADDED_NEWS"] = th.zeros(768, device=self.config.device)

        # Update interest profile
        interest_profile.click_history = combined_click_history
        interest_profile.embedding = th.nan_to_num(
            self.build_user_embedding(combined_click_history, embedding_lookup)
        )

        # Store entity embeddings and weights
        interest_profile.entity_embeddings = entity_lookup
        interest_profile.entity_weights = compute_entity_weights(user_entities, entity_articles)

        return interest_profile

    def build_article_lookup(self, article_set: CandidateSet):
        """Build lookup for article embeddings"""
        embedding_lookup = {}
        if hasattr(article_set, 'embeddings') and article_set.embeddings is not None:
            for article, article_vector in zip(article_set.articles, article_set.embeddings, strict=True):
                if article.article_id not in embedding_lookup:
                    embedding_lookup[article.article_id] = article_vector
        return embedding_lookup

    def build_embeddings_from_articles(self, articles: CandidateSet,
                                     entity_articles: List[Article],
                                     user_entities: List[Dict[str, str]]):
        """Build entity embeddings from articles mentioning entities"""
        entity_uuids_by_name = {
            article.raw_data["entity_name"]: article.article_id
            for article in entity_articles
            if article.raw_data and "entity_name" in article.raw_data
        }

        entity_embeddings_by_uuid = {}

        for entity in user_entities:
            entity_name = entity["name"]
            entity_type = entity["type"]

            embedding_lookup = self.build_article_lookup(articles)
            embedding_lookup["PADDED_NEWS"] = th.zeros([768], device=self.config.device)

            # Find articles mentioning this entity
            relevant_articles = find_entity_articles(entity_name, entity_type, articles.articles)
            entity_clicks = [Click(article_id=article.article_id) for article in relevant_articles]

            if self.config.entity_embedding == "nrms":
                entity_embedding = self.build_user_embedding(entity_clicks, embedding_lookup)
            else:
                entity_embedding = self.average_click_embeddings(entity_clicks, embedding_lookup)

            # Only add if we found relevant articles
            if any(entity_embedding.squeeze() != embedding_lookup["PADDED_NEWS"]):
                entity_uuid = entity_uuids_by_name.get(entity_name)
                if entity_uuid:
                    entity_embeddings_by_uuid[entity_uuid] = entity_embedding

        return entity_embeddings_by_uuid

    def build_embeddings_from_definitions(self, entity_articles: List[Article]):
        """Build embeddings from entity definitions"""
        entity_article_set = self.article_embedder(CandidateSet(articles=entity_articles))

        entity_embeddings_by_uuid = {
            article.article_id: embedding
            for article, embedding in zip(entity_articles, entity_article_set.embeddings)
        }

        return entity_embeddings_by_uuid

    def build_user_embedding(self, click_history: List[Click], article_embeddings):
        """Build user embedding from click history"""
        article_ids = [click.article_id for click in click_history][-self.config.max_clicks_per_user:]

        padded_positions = self.config.max_clicks_per_user - len(article_ids)
        assert padded_positions >= 0

        article_ids = ["PADDED_NEWS"] * padded_positions + article_ids
        default = article_embeddings["PADDED_NEWS"]

        clicked_article_embeddings = [
            article_embeddings.get(clicked_article, default).squeeze().to(self.config.device)
            for clicked_article in article_ids
        ]

        clicked_news_vector = (
            th.stack(clicked_article_embeddings, dim=0)
            .unsqueeze(0)
            .to(self.config.device)
        )

        return self.user_encoder(clicked_news_vector)

    def average_click_embeddings(self, click_history: List[Click], article_embeddings):
        """Average embeddings from click history"""
        article_ids = [click.article_id for click in click_history][-self.config.max_clicks_per_user:]

        default = article_embeddings["PADDED_NEWS"]
        clicked_article_embeddings = [
            article_embeddings.get(clicked_article, default).squeeze().to(self.config.device)
            for clicked_article in article_ids
        ]

        if len(clicked_article_embeddings) == 0:
            return default

        stacked = th.stack(clicked_article_embeddings, dim=0)
        averaged_click_vector = th.mean(stacked, dim=0).to(self.config.device)

        return averaged_click_vector
