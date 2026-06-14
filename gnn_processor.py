import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATv2Conv, HeteroConv
from tqdm import tqdm

from kg import BayesianMedicalKG

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def prepare_geometric_data(kd: BayesianMedicalKG) -> HeteroData:
    data = HeteroData()

    with kd.driver.session() as session:
        try:
            # Get linked complex-simple pairs and their UMLS connections
            concept_query = """
            MATCH (c1:Concept)-[r1:HAS_SIMPLE_FORM]->(c2:Concept)
            WITH c1, c2, r1
            ORDER BY c1.id, c2.id
            WHERE c1.source_type = 'COMPLEX' AND c2.source_type = 'SIMPLE'
            OPTIONAL MATCH (c1)-[r2:HAS_UMLS]->(u:UMLS)
            OPTIONAL MATCH (c2)-[r3:HAS_UMLS]->(u)
            RETURN c1.id as complex_id, c2.id as simple_id, u.cui as umls_cui,
                   c1.text as complex_text, c2.text as simple_text,
                   c1.vector as complex_vector, c2.vector as simple_vector,
                   c1.likelihood as complex_likelihood, c2.likelihood as simple_likelihood,
                   r1.confidence as simple_conf,
                   r2.confidence as umls_conf1,
                   r3.confidence as umls_conf2
            """
            result = session.run(concept_query)
            pairs_data = [r for r in result]

            logger.info(f"Found {len(pairs_data)} complex-simple pairs")

            # Process nodes and edges
            complex_features = []
            simple_features = []
            umls_features = []
            complex_simple_edges = []
            complex_umls_edges = []
            simple_umls_edges = []
            edge_conf_dict = defaultdict(list)

            # Track unique nodes
            complex_ids = {}
            simple_ids = {}
            umls_ids = {}

            # Process pairs
            for pair in pairs_data:
                # Process complex node
                if pair['complex_id'] not in complex_ids:
                    complex_idx = len(complex_ids)
                    complex_ids[pair['complex_id']] = complex_idx
                    vector = torch.tensor(pair['complex_vector'] if pair['complex_vector'] else [0] * 768)
                    likelihood = torch.tensor([pair['complex_likelihood'] if pair['complex_likelihood'] else 0.5])
                    complex_features.append(torch.cat([vector, likelihood]))
                complex_idx = complex_ids[pair['complex_id']]

                # Process simple node
                if pair['simple_id'] not in simple_ids:
                    simple_idx = len(simple_ids)
                    simple_ids[pair['simple_id']] = simple_idx
                    vector = torch.tensor(pair['simple_vector'] if pair['simple_vector'] else [0] * 768)
                    likelihood = torch.tensor([pair['simple_likelihood'] if pair['simple_likelihood'] else 0.5])
                    simple_features.append(torch.cat([vector, likelihood]))
                simple_idx = simple_ids[pair['simple_id']]

                # Process UMLS node if exists
                if pair['umls_cui']:
                    if pair['umls_cui'] not in umls_ids:
                        umls_idx = len(umls_ids)
                        umls_ids[pair['umls_cui']] = umls_idx
                        # Initialize UMLS features with a base embedding
                        umls_features.append(torch.zeros(768 + 1))  # Match concept feature dimension
                    umls_idx = umls_ids[pair['umls_cui']]

                    # Add UMLS edges if they exist
                    if pair['umls_conf1']:
                        complex_umls_edges.append([complex_idx, umls_idx])
                        edge_conf_dict['complex_umls'].append(pair['umls_conf1'])
                    if pair['umls_conf2']:
                        simple_umls_edges.append([simple_idx, umls_idx])
                        edge_conf_dict['simple_umls'].append(pair['umls_conf2'])

                # Add complex-simple edge
                complex_simple_edges.append([complex_idx, simple_idx])
                edge_conf_dict['complex_simple'].append(pair['simple_conf'] if pair['simple_conf'] else 0.5)

            # Stack features
            if complex_features:
                data['concept'].x = torch.stack(complex_features + simple_features)
                if umls_features:  # Only add UMLS features if they exist
                    data['umls'].x = torch.stack(umls_features)

                # Create masks
                num_complex = len(complex_features)
                num_simple = len(simple_features)
                data['concept'].complex_mask = torch.cat([
                    torch.ones(num_complex, dtype=torch.bool),
                    torch.zeros(num_simple, dtype=torch.bool)
                ])
                data['concept'].simple_mask = torch.cat([
                    torch.zeros(num_complex, dtype=torch.bool),
                    torch.ones(num_simple, dtype=torch.bool)
                ])

                # Add edges with correct index mapping
                if complex_simple_edges:
                    edge_index = torch.tensor(complex_simple_edges).t()
                    edge_index[1] += num_complex  # Offset for simple nodes
                    data['concept', 'HAS_SIMPLE_FORM', 'concept'].edge_index = edge_index
                    data['concept', 'HAS_SIMPLE_FORM', 'concept'].edge_attr = torch.tensor(
                        edge_conf_dict['complex_simple']).unsqueeze(-1)

                if complex_umls_edges:
                    data['concept', 'HAS_UMLS', 'umls'].edge_index = torch.tensor(complex_umls_edges).t()
                    data['concept', 'HAS_UMLS', 'umls'].edge_attr = torch.tensor(
                        edge_conf_dict['complex_umls']).unsqueeze(-1)

                if simple_umls_edges:
                    data['umls', 'rev_HAS_UMLS', 'concept'].edge_index = torch.tensor(simple_umls_edges).t()
                    data['umls', 'rev_HAS_UMLS', 'concept'].edge_attr = torch.tensor(
                        edge_conf_dict['simple_umls']).unsqueeze(-1)

                # Add confidence dictionary
                data.confidence_dict = {
                    ('concept', 'HAS_SIMPLE_FORM', 'concept'):
                        torch.tensor(edge_conf_dict['complex_simple']),
                    ('concept', 'HAS_UMLS', 'umls'):
                        torch.tensor(edge_conf_dict['complex_umls']) if complex_umls_edges else torch.tensor([]),
                    ('umls', 'rev_HAS_UMLS', 'concept'):
                        torch.tensor(edge_conf_dict['simple_umls']) if simple_umls_edges else torch.tensor([])
                }

                # Add edge attribute dictionary
                data.edge_attr_dict = {
                    edge_type: torch.cat([
                        torch.ones_like(conf.unsqueeze(-1)),
                        conf.unsqueeze(-1)
                    ], dim=-1)
                    for edge_type, conf in data.confidence_dict.items()
                    if conf.numel() > 0
                }

            logger.info(f"Processed {len(complex_features)} complex nodes")
            logger.info(f"Processed {len(simple_features)} simple nodes")
            logger.info(f"Processed {len(umls_features)} UMLS nodes")
            logger.info(f"Created {len(complex_simple_edges)} complex-simple edges")
            logger.info(f"Created {len(complex_umls_edges)} complex-UMLS edges")
            logger.info(f"Created {len(simple_umls_edges)} simple-UMLS edges")

            return data

        except Exception as e:
            logger.error(f"Error in prepare_geometric_data: {str(e)}")
            raise
class ConfidenceGATLayer(nn.Module):
    """GAT layer with confidence-weighted attention"""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float, edge_dim: int):
        super().__init__()
        # Edge types from KD
        self.edge_types = [
            ('concept', 'HAS_SIMPLE_FORM', 'concept'),
            ('concept', 'HAS_UMLS', 'umls'),
            ('umls', 'rev_HAS_UMLS', 'concept')
        ]

        # GAT convolutions for each edge type
        self.conv_dict = {
            edge_type: GATv2Conv(
                in_channels=hidden_dim,
                out_channels=hidden_dim // num_heads,
                heads=num_heads,
                dropout=dropout,
                edge_dim=edge_dim,  # [base_feat, confidence]
                add_self_loops=edge_type[0] == edge_type[2]  # Self-loops only for same node type
            ) for edge_type in self.edge_types
        }

        # Confidence projection layers
        self.conf_projection = nn.ModuleDict({
            str(edge_type): nn.Sequential(
                nn.Linear(edge_dim + 1, edge_dim + 1),  # Changed from edge_dim to edge_dim+1
                nn.LayerNorm(edge_dim + 1),
                nn.GELU(),
                nn.Linear(edge_dim + 1, 1),  # Input dim here is now edge_dim+1
                nn.Sigmoid()
            ) for edge_type in self.edge_types
        })

        self.conv = HeteroConv(self.conv_dict, aggr='mean')

    def forward(self, x_dict, edge_index_dict, edge_attr_dict, confidence_dict):
        # Process each edge type
        attention_weights = {}
        scaled_attr_dict = {}

        for edge_type in self.edge_types:
            # Get edge attributes and confidence scores
            edge_attr = edge_attr_dict[edge_type]
            conf = confidence_dict[edge_type].unsqueeze(-1)

            # Project and scale edge features with confidence
            combined_feat = torch.cat([edge_attr, conf], dim=-1)
            conf_weight = self.conf_projection[str(edge_type)](combined_feat)
            scaled_attr = edge_attr * conf_weight
            scaled_attr_dict[edge_type] = scaled_attr

            # Compute attention weights
            _, attention = self.conv_dict[edge_type](
                (x_dict[edge_type[0]], x_dict[edge_type[2]]),
                edge_index_dict[edge_type],
                scaled_attr,
                return_attention_weights=True
            )
            attention_weights[edge_type] = attention

        # Forward pass with scaled attributes
        out_dict = self.conv(x_dict, edge_index_dict, scaled_attr_dict)
        return out_dict, attention_weights, scaled_attr_dict


class MedicalGATProcessor(nn.Module):
    def __init__(self,
                 concept_in_dim: int,  # Actual concept dimension
                 umls_in_dim: int,  # Actual UMLS dimension
                 hidden_dim: int = 256,
                 num_heads: int = 8,
                 num_layers: int = 3,
                 dropout: float = 0.2):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        # Separate input projections for each node type
        self.concept_projection = nn.Sequential(
            nn.Linear(concept_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.umls_projection = nn.Sequential(
            nn.Linear(umls_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # GAT layers with layer norms
        self.gat_layers = nn.ModuleList([
            ConfidenceGATLayer(hidden_dim, num_heads, dropout, edge_dim=2)
            for _ in range(num_layers)
        ])

        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])

        # Reconstruction decoders (separate for each node type)
        self.concept_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, concept_in_dim)
        )

        self.umls_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, umls_in_dim)
        )

        # Task-specific heads
        self.readability_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.type_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2)  # COMPLEX vs SIMPLE
        )

        # Confidence scaling layer
        self.confidence_scaling = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.Sigmoid()
        )

    def forward(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        # Initial projections using separate projections
        x_dict = {
            'concept': self.concept_projection(data['concept'].x),
            'umls': self.umls_projection(data['umls'].x)
        }

        # Store for residual
        initial_embeds = {k: v.clone() for k, v in x_dict.items()}

        # Process through GAT layers
        attention_weights = []
        layer_outputs = []
        edge_scalings = []

        for i, (gat_layer, layer_norm) in enumerate(zip(self.gat_layers, self.layer_norms)):
            # Current features for residual
            prev_x_dict = {k: v.clone() for k, v in x_dict.items()}

            # GAT layer with confidence
            out_dict, attn_weights, edge_scales = gat_layer(
                x_dict,
                data.edge_index_dict,
                data.edge_attr_dict,
                data.confidence_dict
            )

            # Residual connection and normalization
            x_dict = {
                k: layer_norm(v + prev_x_dict[k] + initial_embeds[k])
                for k, v in out_dict.items()
            }

            attention_weights.append(attn_weights)
            layer_outputs.append(x_dict)
            edge_scalings.append(edge_scales)

        # Compute reconstructions using separate decoders
        reconstructions = {
            'concept': self.concept_decoder(x_dict['concept']),
            'umls': self.umls_decoder(x_dict['umls'])
        }

        # Task-specific predictions
        readability_scores = self.readability_head(x_dict['concept'])
        type_logits = self.type_head(x_dict['concept'])

        return {
            'embeddings': x_dict,
            'reconstructions': reconstructions,
            'readability_scores': readability_scores,
            'type_logits': type_logits,
            'attention_weights': attention_weights,
            'layer_outputs': layer_outputs,
            'edge_scalings': edge_scalings
        }

class ConfidenceWeightedMedicalGATLoss(nn.Module):
    def __init__(self,
                 margin: float = 0.3,
                 reconstruction_weight: float = 1.0,
                 triplet_weight: float = 1.0,
                 readability_weight: float = 0.5,
                 type_weight: float = 0.3):
        super().__init__()
        self.margin = margin
        self.reconstruction_weight = reconstruction_weight
        self.triplet_weight = triplet_weight
        self.readability_weight = readability_weight
        self.type_weight = type_weight

    def get_hard_negatives(self, complex_embeds: torch.Tensor,
                           simple_embeds: torch.Tensor,
                           conf_scores: torch.Tensor,
                           k: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
        """Find semi-hard negative examples weighted by confidence"""
        with torch.no_grad():
            # Print debug info
            logger.info(f"Complex embeds shape: {complex_embeds.shape}")
            logger.info(f"Simple embeds shape: {simple_embeds.shape}")
            logger.info(f"Confidence scores shape: {conf_scores.shape}")

            # Get dimensions
            num_complex = complex_embeds.size(0)
            num_simple = simple_embeds.size(0)

            # Ensure conf_scores matches simple embeddings
            if len(conf_scores) != num_simple:
                logger.warning(f"Confidence scores don't match simple embeddings. Adjusting...")
                conf_scores = torch.ones(num_simple, device=complex_embeds.device)

            # Compute pairwise distances
            dist_matrix = torch.cdist(complex_embeds, simple_embeds)  # [num_complex, num_simple]

            # Create confidence matrix
            conf_matrix = conf_scores.unsqueeze(0).expand(num_complex, -1)

            # Weight distances
            weighted_dist = dist_matrix * conf_matrix

            # For each complex embedding, find its closest simple embedding
            closest_simple_idx = torch.argmin(dist_matrix, dim=1)
            pos_dist = torch.gather(weighted_dist, 1, closest_simple_idx.unsqueeze(1)).squeeze(1)

            # Find semi-hard negatives
            mask = (weighted_dist > pos_dist.unsqueeze(1)) & \
                   (weighted_dist < pos_dist.unsqueeze(1) + self.margin)

            negative_indices = []
            negative_weights = []

            for i in range(num_complex):
                row_mask = mask[i]
                valid_indices = torch.where(row_mask)[0]

                if len(valid_indices) > 0:
                    # Sample k indices weighted by confidence
                    weights = conf_scores[valid_indices]
                    prob = F.softmax(weights, dim=0)
                    sampled_idx = valid_indices[
                        torch.multinomial(prob, min(k, len(valid_indices)))
                    ]
                else:
                    # Fallback to random sampling
                    sampled_idx = torch.randperm(num_simple, device=complex_embeds.device)[:k]

                negative_indices.append(sampled_idx)
                negative_weights.append(conf_scores[sampled_idx])

            try:
                return torch.stack(negative_indices), torch.stack(negative_weights)
            except:
                # Fallback to random negatives if stacking fails
                rand_neg_idx = torch.randint(0, num_simple, (num_complex, k), device=complex_embeds.device)
                rand_weights = torch.ones(num_complex, k, device=complex_embeds.device)
                return rand_neg_idx, rand_weights

    def weighted_triplet_loss(self, anchor: torch.Tensor,
                              positive: torch.Tensor,
                              negative_indices: torch.Tensor,
                              pos_conf: torch.Tensor,
                              simple_embeds: torch.Tensor) -> torch.Tensor:
        """Confidence-weighted triplet loss with proper negative handling"""
        # anchor shape: [num_edges, hidden_dim]
        # positive shape: [num_edges, hidden_dim]
        # negative_indices shape: [num_edges, k]
        # pos_conf shape: [num_edges]
        # simple_embeds shape: [num_simple, hidden_dim]

        # Compute positive distances
        pos_dist = F.pairwise_distance(anchor, positive)  # [num_edges]

        # Get negative embeddings using index_select
        # Reshape negative_indices to [num_edges * k]
        flat_neg_indices = negative_indices.view(-1)
        # Get all negative embeddings at once [num_edges * k, hidden_dim]
        all_negatives = simple_embeds[flat_neg_indices]
        # Reshape back to [num_edges, k, hidden_dim]
        all_negatives = all_negatives.view(anchor.size(0), -1, anchor.size(1))

        # Compute negative distances for all k negatives
        # Expand anchor to match negatives shape
        anchor_expanded = anchor.unsqueeze(1)  # [num_edges, 1, hidden_dim]

        # Compute distances for all negatives at once
        neg_dists = torch.norm(anchor_expanded - all_negatives, p=2, dim=2)  # [num_edges, k]

        # Take the hardest negative for each anchor
        neg_dist, _ = neg_dists.min(dim=1)  # [num_edges]

        # Weight by confidence scores
        weighted_pos = pos_dist * pos_conf
        weighted_neg = neg_dist * pos_conf  # Using same confidence for neg as they're derived from pos pairs

        # Compute final loss
        loss = F.relu(weighted_pos - weighted_neg + self.margin)
        return loss.mean()

    def confidence_weighted_reconstruction_loss(self,
                                                original: torch.Tensor,
                                                reconstruction: torch.Tensor,
                                                confidence: torch.Tensor) -> torch.Tensor:
        """Reconstruction loss weighted by confidence scores"""
        # Compute MSE loss per node
        mse = F.mse_loss(reconstruction, original, reduction='none').mean(dim=1)

        # For concept nodes, use average confidence per node
        if len(mse) != len(confidence):
            # Create a default confidence of 1.0 for all nodes
            node_confidence = torch.ones_like(mse)
            return mse.mean()
        else:
            # If dimensions match, use provided confidence
            weighted_mse = mse * confidence
            return weighted_mse.mean()

    def forward(self, outputs: Dict[str, torch.Tensor], batch: HeteroData) -> Dict[str, torch.Tensor]:
        losses = {}

        try:
            # Get embeddings and masks
            concept_embeds = outputs['embeddings']['concept']

            # Split complex and simple embeddings
            complex_mask = batch['concept'].complex_mask
            simple_mask = batch['concept'].simple_mask

            complex_embeds = concept_embeds[complex_mask]
            simple_embeds = concept_embeds[simple_mask]

            # Get edges
            edge_type = ('concept', 'HAS_SIMPLE_FORM', 'concept')
            edge_index = batch.edge_index_dict[edge_type]
            edge_conf = batch.confidence_dict[edge_type]

            # Get source and destination indices
            src_idx = edge_index[0]
            num_complex = complex_mask.sum()
            dst_idx = edge_index[1] - num_complex

            # Get anchor and positive pairs
            anchor = complex_embeds[src_idx]  # [num_edges, hidden_dim]
            positive = simple_embeds[dst_idx]  # [num_edges, hidden_dim]

            # Sample negative indices for each anchor
            k = 5  # number of negatives per anchor
            num_simple = len(simple_embeds)

            negative_indices = torch.randint(
                0, num_simple,
                (len(src_idx), k),
                device=edge_index.device
            )

            # Simplified negative sampling - skip positives check
            for i in range(len(src_idx)):
                positive_idx = dst_idx[i].item()
                for j in range(k):
                    if negative_indices[i, j].item() == positive_idx:
                        negative_indices[i, j] = (positive_idx + 1) % num_simple

            # Compute triplet loss
            losses['triplet'] = self.weighted_triplet_loss(
                anchor,
                positive,
                negative_indices,
                edge_conf,
                simple_embeds
            )

            # Reconstruction loss for each node type
            for node_type in outputs['reconstructions']:
                orig = batch[node_type].x
                recon = outputs['reconstructions'][node_type]

                # Default confidence of 1.0 for reconstruction
                conf = torch.ones(len(orig), device=orig.device)

                losses[f'reconstruction_{node_type}'] = \
                    self.confidence_weighted_reconstruction_loss(orig, recon, conf)

            # Type prediction loss
            if hasattr(batch['concept'], 'source_types'):
                losses['type'] = F.cross_entropy(
                    outputs['type_logits'],
                    batch['concept'].source_types
                )

            # Readability loss
            if hasattr(batch['concept'], 'readability_scores'):
                losses['readability'] = F.smooth_l1_loss(
                    outputs['readability_scores'],
                    batch['concept'].readability_scores
                )

            # Total loss
            losses['total'] = (
                    self.triplet_weight * losses['triplet'] +
                    self.reconstruction_weight * sum(
                v for k, v in losses.items() if 'reconstruction' in k
            ) +
                    self.type_weight * losses.get('type', 0.0) +
                    self.readability_weight * losses.get('readability', 0.0)
            )

        except Exception as e:
            logger.error(f"Error in loss computation: {str(e)}")
            logger.error(f"Complex embeddings shape: {complex_embeds.shape}")
            logger.error(f"Simple embeddings shape: {simple_embeds.shape}")
            logger.error(f"Edge index shape: {edge_index.shape}")
            logger.error(f"Edge confidence shape: {edge_conf.shape}")
            logger.error(f"Source index range: [{src_idx.min()}, {src_idx.max()}]")
            logger.error(f"Destination index range: [{dst_idx.min()}, {dst_idx.max()}]")
            raise

        return losses


def train_medical_gat(kd,
                      num_epochs: int = 300,
                      batch_size: int = 32,
                      lr: float = 1e-4,
                      device: str = None,
                      save_dir: str = 'checkpoints',
                      val_freq: int = 5) -> MedicalGATProcessor:
    """Train the GAT model with validation"""

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")

    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)

    # Prepare data
    data = prepare_geometric_data(kd)

    # Split data for validation (80-20 split)
    num_edges = data['concept', 'HAS_SIMPLE_FORM', 'concept'].edge_index.size(1)
    indices = torch.randperm(num_edges)
    train_size = int(0.8 * num_edges)

    train_mask = torch.zeros(num_edges, dtype=torch.bool)
    val_mask = torch.zeros(num_edges, dtype=torch.bool)
    train_mask[indices[:train_size]] = True
    val_mask[indices[train_size:]] = True

    # Store masks in data
    data['concept', 'HAS_SIMPLE_FORM', 'concept'].train_mask = train_mask
    data['concept', 'HAS_SIMPLE_FORM', 'concept'].val_mask = val_mask

    logger.info(f"Concept features shape: {data['concept'].x.shape}")
    logger.info(
        f"UMLS features shape: {data['umls'].x.shape if 'umls' in data and hasattr(data['umls'], 'x') else 'No UMLS features'}")

    concept_in_dim = data['concept'].x.shape[1]
    umls_in_dim = data['umls'].x.shape[1] if 'umls' in data and hasattr(data['umls'], 'x') else concept_in_dim

    model = MedicalGATProcessor(
        concept_in_dim=concept_in_dim,
        umls_in_dim=umls_in_dim,
        hidden_dim=256,
        num_heads=8,
        num_layers=3
    ).to(device)

    data = data.to(device)
    logger.info("Data prepared and moved to device")

    loss_fn = ConfidenceWeightedMedicalGATLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    best_val_loss = float('inf')
    train_stats = []
    val_stats = []

    def compute_metrics(losses, phase="train"):
        return {
            f"{phase}_triplet": losses['triplet'].item(),
            f"{phase}_recon": sum(v.item() for k, v in losses.items() if 'reconstruction' in k),
            f"{phase}_total": losses['total'].item()
        }

    logger.info("Starting training...")
    for epoch in tqdm(range(num_epochs), desc="Training"):
        # Training phase
        model.train()
        optimizer.zero_grad()

        try:
            # Forward pass with train mask
            outputs = model(data)
            data['concept', 'HAS_SIMPLE_FORM', 'concept'].edge_mask = train_mask
            losses = loss_fn(outputs, data)

            # Backward pass
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # Compute training metrics
            train_metrics = compute_metrics(losses, "train")
            train_metrics['epoch'] = epoch
            train_metrics['lr'] = optimizer.param_groups[0]['lr']
            train_stats.append(train_metrics)

            # Validation phase
            if epoch % val_freq == 0:
                model.eval()
                with torch.no_grad():
                    # Forward pass with validation mask
                    val_outputs = model(data)
                    data['concept', 'HAS_SIMPLE_FORM', 'concept'].edge_mask = val_mask
                    val_losses = loss_fn(val_outputs, data)

                    # Compute validation metrics
                    val_metrics = compute_metrics(val_losses, "val")
                    val_metrics['epoch'] = epoch
                    val_stats.append(val_metrics)

                    # Log both training and validation metrics
                    logger.info(f"\nEpoch {epoch}")
                    logger.info("Training metrics:")
                    for k, v in train_metrics.items():
                        logger.info(f"{k}: {v:.4f}")
                    logger.info("Validation metrics:")
                    for k, v in val_metrics.items():
                        logger.info(f"{k}: {v:.4f}")

                    # Save best model based on validation loss
                    if val_losses['total'] < best_val_loss:
                        best_val_loss = val_losses['total']
                        checkpoint = {
                            'epoch': epoch,
                            'model_state_dict': model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict(),
                            'train_loss': losses['total'].item(),
                            'val_loss': best_val_loss,
                            'train_stats': train_stats,
                            'val_stats': val_stats,
                            'model_config': {
                                'concept_in_dim': concept_in_dim,
                                'umls_in_dim': umls_in_dim,
                                'hidden_dim': model.hidden_dim,
                                'num_heads': model.num_heads,
                                'num_layers': model.num_layers
                            }
                        }
                        torch.save(checkpoint, save_dir / 'best_medical_gat.pt')

        except RuntimeError as e:
            logger.error(f"Error during training step: {e}")
            raise

        scheduler.step()

    # Save final stats
    final_stats = {
        'train': train_stats,
        'validation': val_stats
    }
    with open(save_dir / 'training_stats.json', 'w') as f:
        json.dump(final_stats, f, indent=2)

    logger.info("Training completed!")
    return model

def get_node_embeddings(model: MedicalGATProcessor,
                        data: HeteroData,
                        device: str = None) -> Tuple[Dict[str, torch.Tensor], Dict]:
    """Get normalized node embeddings from trained model"""
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = model.to(device)
    model.eval()

    try:
        with torch.no_grad():
            # Process entire graph at once instead of batching
            outputs = model(data.to(device))

            # Get embeddings for each node type
            embeddings = {}
            for node_type in data.node_types:
                node_embeddings = outputs['embeddings'][node_type]
                embeddings[node_type] = F.normalize(node_embeddings, p=2, dim=1).cpu()

            # Get metadata
            metadata = {
                'attention_weights': outputs['attention_weights'],
                'confidence_scalings': outputs['edge_scalings'],
                'readability_scores': outputs['readability_scores'].cpu(),
                'type_predictions': torch.argmax(outputs['type_logits'], dim=1).cpu()
            }

            return embeddings, metadata

    except Exception as e:
        logger.error(f"Error during embedding generation: {str(e)}")
        raise

if __name__ == "__main__":
    import os
    import neo4j
    from neo4j import GraphDatabase

    # Neo4j connection parameters with proper error handling
    MAX_RETRIES = 3
    retries = 0

    while retries < MAX_RETRIES:
        try:
            # Neo4j credentials
            uri = "bolt://localhost:7687"
            auth = ("neo4j", "Iamgod123*")  # Tuple of username and password

            # Create connection params
            neo4j_params = {
                "uri": uri,
                "auth": auth,
                "batch_size": 100
            }

            print("Testing connection...")
            # Test direct connection first
            driver = GraphDatabase.driver(neo4j_params["uri"], auth=neo4j_params["auth"])
            with driver.session() as session:
                result = session.run("RETURN 1 as test")
                print(f"Direct connection test: {result.single()['test']}")
            driver.close()

            # Initialize KD with correct parameter format
            kd = BayesianMedicalKG(
                uri=neo4j_params["uri"],
                user=neo4j_params["auth"][0],
                password=neo4j_params["auth"][1],
                batch_size=neo4j_params["batch_size"]
            )
            print("Connection successful!")
            break

        except neo4j.exceptions.AuthError:
            print("Authentication failed. Please check your credentials.")
            retries += 1
            if retries == MAX_RETRIES:
                print("Maximum retries reached. Exiting.")
                exit(1)

        except neo4j.exceptions.ServiceUnavailable:
            print("Neo4j database is not accessible. Please make sure it's running.")
            exit(1)

        except Exception as e:
            print(f"Unexpected error: {str(e)}")
            import traceback
            traceback.print_exc()
            exit(1)

    try:
        csv_path = 'extracted_texts.csv'
        state_path = 'medical_kd_state.pkl'

        # Check if we're loading existing state
        if os.path.exists(state_path):
            print(f"Loading existing knowledge domain from {state_path}")
            kd.load_state(state_path)
            print("Knowledge domain loaded successfully")

            # Prepare data for GNN
            print("Preparing geometric data...")
            data = prepare_geometric_data(kd)
           # print(f"Data prepared successfully with {len(data['concept'].x)} concepts and {len(data['umls'].x)} UMLS nodes")

            # Train model
            print("Starting GAT training...")
            model = train_medical_gat(
                kd,
                num_epochs=300,
                batch_size=32,
                lr=1e-4,
                device='cuda' if torch.cuda.is_available() else 'cpu',
                save_dir='medical_gat_checkpoints'
            )

            # Get embeddings
            print("Generating embeddings...")
            data = data.to('cuda' if torch.cuda.is_available() else 'cpu')
            embeddings, metadata = get_node_embeddings(model, data)

            # Save embeddings and metadata
            print("Saving results...")
            save_data = {
                'embeddings': embeddings,
                'metadata': metadata,
                'model_config': {
                    'hidden_dim': model.num_layers,
                    'num_heads': 8,
                    'num_layers': 3
                }
            }
            torch.save(save_data, 'medical_kg_embeddings.pt')

            print("Process completed successfully!")

        else:
            print("No existing state found. Please run KD processing first.")
            exit(1)

    except Exception as e:
        print(f"An error occurred during processing: {str(e)}")
        import traceback
        traceback.print_exc()
        exit(1)

    finally:
        try:
            if 'driver' in locals():
                driver.close()
            if 'kd' in locals():
                kd.close()
        except Exception as e:
            print(f"Error during cleanup: {e}")


'''if __name__ == "__main__":
    import neo4j
    from neo4j import GraphDatabase

    # Correct connection parameters
    params = {
        "uri": "bolt://localhost:7687",
        "auth": ("neo4j", "Iamgod123*")  # Changed from user/password to auth tuple
    }

    # Test basic Neo4j connection first
    try:
        print("Testing direct Neo4j connection...")
        driver = GraphDatabase.driver(params["uri"], auth=params["auth"])
        with driver.session() as session:
            result = session.run("RETURN 1 as test")
            print(f"Direct connection successful: {result.single()['test']}")
        driver.close()
        print("Direct connection test completed")

        print("\nTesting BayesianMedicalKD initialization...")
        # Update BayesianMedicalKD parameters to match driver requirements
        kd = BayesianMedicalKD(
            uri=params["uri"],
            user=params["auth"][0],
            password=params["auth"][1]
        )
        print("KD initialization successful")

        if os.path.exists('medical_kd_state.pkl'):
            print("\nLoading existing state...")
            kd.load_state('medical_kd_state.pkl')
            print("State loaded successfully")

        print("\nPreparing geometric data...")
        data = prepare_geometric_data(kd)
        print("Data preparation successful")

        kd.close()
        print("Connection closed properly")

    except neo4j.exceptions.AuthError as e:
        print(f"Authentication error: {e}")
        print("Current params:", params)
    except Exception as e:
        print(f"Other error: {e}")
        print(f"Error type: {type(e)}")
        import traceback
        traceback.print_exc()
    finally:
        try:
            if 'driver' in locals():
                driver.close()
            if 'kd' in locals():
                kd.close()
        except:
            pass
'''