# pyright: basic

from lenskit.pipeline import PipelineBuilder

from poprox_concepts import CandidateSet, InterestProfile
from poprox_recommender.components.embedders import NRMSArticleEmbedder
from poprox_recommender.components.embedders.article import NRMSArticleEmbedderConfig
from poprox_recommender.components.embedders.user import NRMSUserEmbedder, NRMSUserEmbedderConfig
from poprox_recommender.components.embedders.user_entity_prefs import UserEntityConfig, UserEntityEmbedder
from poprox_recommender.components.joiners.score import ScoreFusion
from poprox_recommender.components.rankers.topk import TopkRanker
from poprox_recommender.components.scorers.article import ArticleScorer
from poprox_recommender.paths import model_file_path

##TODO:
# allow weights for the scores (1/-1)
# add knowledge base integration for entity descriptions
# support entity clustering and similarity


def configure(builder: PipelineBuilder, num_slots: int, device: str):
    # standard practice is to put these calls in this order, to reuse logic
    # Define pipeline inputs
    i_candidates = builder.create_input("candidate", CandidateSet)
    i_clicked = builder.create_input("clicked", CandidateSet)
    i_profile = builder.create_input("profile", InterestProfile)

    # Embed candidate and clicked articles
    ae_config = NRMSArticleEmbedderConfig(
        model_path=model_file_path("nrms-mind/news_encoder.safetensors"), device=device
    )
    e_candidates = builder.add_component("candidate-embedder", NRMSArticleEmbedder, ae_config, article_set=i_candidates)
    e_clicked = builder.add_component(
        "history-NRMSArticleEmbedder", NRMSArticleEmbedder, ae_config, article_set=i_clicked
    )

    # Embed the user (historical clicks)
    ue_config = NRMSUserEmbedderConfig(model_path=model_file_path("nrms-mind/user_encoder.safetensors"), device=device)
    e_user = builder.add_component(
        "user-embedder",
        NRMSUserEmbedder,
        ue_config,
        candidate_articles=e_candidates,
        clicked_articles=e_clicked,
        interest_profile=i_profile,
    )

    # Embed the user (positive entity preferences)
    ue_config_positive = UserEntityConfig(
        model_path=model_file_path("nrms-mind/user_encoder.safetensors"),
        device=device,
        embedding_source="static",
        entity_embedding="nrms",
        entity_pref_values=[4, 5],  # High preferences
    )
    e_user_positive_entities = builder.add_component(
        "pos-entity-embedder",
        UserEntityEmbedder,
        ue_config_positive,
        candidate_articles=e_candidates,
        clicked_articles=e_clicked,
        interest_profile=i_profile,
    )

    # Embed the user (negative entity preferences)
    ue_config_negative = UserEntityConfig(
        model_path=model_file_path("nrms-mind/user_encoder.safetensors"),
        device=device,
        embedding_source="static",
        entity_embedding="nrms",
        entity_pref_values=[1, 2],  # Low preferences
    )
    e_user_negative_entities = builder.add_component(
        "neg-entity-embedder",
        UserEntityEmbedder,
        ue_config_negative,
        candidate_articles=e_candidates,
        clicked_articles=e_clicked,
        interest_profile=i_profile,
    )

    # Score and rank articles (history)
    n_scorer = builder.add_component("scorer", ArticleScorer, candidate_articles=e_candidates, interest_profile=e_user)

    # Score and rank articles (positive entities)
    positive_entity_score = builder.add_component(
        "positive_entity_score",
        ArticleScorer,
        candidate_articles=builder.node("candidate-embedder"),
        interest_profile=e_user_positive_entities,
    )

    # Score and rank articles (negative entities)
    negative_entity_score = builder.add_component(
        "negative_entity_score",
        ArticleScorer,
        candidate_articles=builder.node("candidate-embedder"),
        interest_profile=e_user_negative_entities,
    )

    # Combine positive and negative entity scores
    entity_fusion = builder.add_component(
        "entity_fusion",
        ScoreFusion,
        {"combiner": "sub"},  # Subtract negative from positive
        candidates1=positive_entity_score,
        candidates2=negative_entity_score,
    )

    # Combine click history and entity scoring
    fusion = builder.add_component(
        "fusion",
        ScoreFusion,
        {"combiner": "avg"},  # Average click and entity scores
        candidates1=n_scorer,
        candidates2=entity_fusion
    )

    # Final ranking
    builder.add_component("recommender", TopkRanker, {"num_slots": num_slots}, candidate_articles=fusion)
