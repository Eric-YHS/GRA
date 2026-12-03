import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import os
from typing import Optional

from src.data import utils
from src.frameworks.noise_schedule import InterpolationTransition, PredefinedNoiseScheduleDiscrete
from src.frameworks import diffusion_utils
from src.metrics.train_metrics import TrainLossDiscrete, TrainLossVLB
from src.metrics.sampling_metrics import compute_retrosynthesis_metrics
from src.models.transformer_model import GraphTransformer, AlignmentMLP, EdgeGINProjector, WeightScheduler
from src.alignment.pca_utils import prepare_and_cache_embeddings

from tqdm import tqdm
from torch_geometric.utils import to_dense_batch



class MarkovBridge(pl.LightningModule):
    def __init__(
            self,
            experiment_name,
            chains_dir,
            graphs_dir,
            checkpoints_dir,
            diffusion_steps,
            diffusion_noise_schedule,
            transition,
            lr,
            weight_decay,
            n_layers,
            hidden_mlp_dims,
            hidden_dims,
            lambda_train,
            dataset_infos,
            train_metrics,
            sampling_metrics,
            visualization_tools,
            extra_features,
            domain_features,
            use_context,
            log_every_steps,
            sample_every_val,
            samples_to_generate,
            samples_to_save,
            samples_per_input,
            chains_to_save,
            number_chain_steps_to_save,
            fix_product_nodes=False,
            loss_type='cross_entropy',
            node_alignment_layer=2,
            node_alignment_weight=0.5,
            node_alignment_dim=256,
            use_continuous_y=False,
            y_embedding_dim=None,
            embeddings_dir='embeddings',
            align_y: bool = False,
            align_y_weight: float = 0.0,
            align_y_dim: int = 64,
            align_y_prod_layer: int = 2,
            align_y_react_layer: int = 4,
            align_y_final_w: float = 0.6,
            align_y_react_only: bool = False,
            react_cls_embedding_pattern: Optional[str] = None,
            node_alignment_projector: str = "mlp",
            node_alignment_edgegin_layers: int = 2,
            node_alignment_teacher_instance_norm: bool = False,
    ):

        super().__init__()

        assert loss_type in ['cross_entropy', 'vlb']

        input_dims = dataset_infos.input_dims
        output_dims = dataset_infos.output_dims
        nodes_dist = dataset_infos.nodes_dist

        self.name = experiment_name
        self.chains_dir = chains_dir
        self.graphs_dir = graphs_dir
        self.checkpoints_dir = checkpoints_dir

        self.model_dtype = torch.float32
        self.T = diffusion_steps
        self.transition = transition

        self.lr = lr
        self.weight_decay = weight_decay

        self.Xdim = input_dims['X']
        self.Edim = input_dims['E']
        self.ydim = input_dims['y']
        self.Xdim_output = output_dims['X']
        self.Edim_output = output_dims['E']
        self.ydim_output = output_dims['y']
        self.node_dist = nodes_dist

        self.dataset_info = dataset_infos
        self.train_metrics = train_metrics
        self.train_loss = TrainLossDiscrete(
            lambda_train) if loss_type != 'vlb' else TrainLossVLB(lambda_train)
        self.val_loss = TrainLossDiscrete(
            lambda_train) if loss_type != 'vlb' else TrainLossVLB(lambda_train)
        self.sampling_metrics = sampling_metrics

        self.visualization_tools = visualization_tools
        self.extra_features = extra_features
        self.domain_features = domain_features
        self.use_context = use_context
        self.embeddings_dir = embeddings_dir

        self.model = GraphTransformer(
            n_layers=n_layers,
            input_dims=input_dims,
            hidden_mlp_dims=hidden_mlp_dims,
            hidden_dims=hidden_dims,
            output_dims=output_dims,
            act_fn_in=nn.ReLU(),
            act_fn_out=nn.ReLU()
        )
        self.noise_schedule = PredefinedNoiseScheduleDiscrete(
            noise_schedule=diffusion_noise_schedule,
            timesteps=diffusion_steps,
        )
        self.transition_model = InterpolationTransition(
            x_classes=self.Xdim_output,
            e_classes=self.Edim_output,
            y_classes=self.ydim_output
        )

        self.fix_product_nodes = fix_product_nodes
        self.loss_type = loss_type
        self.node_alignment_layer = int(node_alignment_layer)
        self.node_alignment_weight = float(node_alignment_weight) if node_alignment_weight is not None else 0.0
        self.node_alignment_dim = int(node_alignment_dim)
        self.enable_node_alignment = self.node_alignment_weight > 0
        self.use_continuous_y = bool(use_continuous_y)
        self.y_embedding_dim = int(y_embedding_dim) if y_embedding_dim is not None else int(self.ydim_output)
        self.lambda_train = lambda_train

        self.align_y = bool(align_y)
        self.align_y_weight = float(align_y_weight)
        self.align_y_dim = int(align_y_dim)
        self.align_y_prod_layer = int(align_y_prod_layer)
        self.align_y_react_layer = int(align_y_react_layer)
        self.align_y_final_w = float(align_y_final_w)
        self.align_y_react_only = bool(align_y_react_only)

        self.react_cls_embedding_pattern = react_cls_embedding_pattern

        self.node_alignment_projector_type = str(node_alignment_projector).lower().strip()
        if self.node_alignment_projector_type not in {"mlp", "edgegin"}:
            raise ValueError(
                "node_alignment_projector must be one of {'mlp','edgegin'}, "
                f"got '{node_alignment_projector}'."
            )
        self.node_alignment_edgegin_layers = int(node_alignment_edgegin_layers)
        self.node_alignment_teacher_instance_norm = bool(node_alignment_teacher_instance_norm)

        # Save only basic hyperparameters to avoid YAML serialization issues
        basic_hparams = {
            'experiment_name': experiment_name,
            'diffusion_steps': diffusion_steps,
            'diffusion_noise_schedule': diffusion_noise_schedule,
            'lr': lr,
            'weight_decay': weight_decay,
            'n_layers': n_layers,
            'hidden_mlp_dims': hidden_mlp_dims,
            'hidden_dims': hidden_dims,
            'lambda_train': lambda_train,
            'use_context': use_context,
            'fix_product_nodes': fix_product_nodes,
            'loss_type': loss_type,
            'node_alignment_layer': self.node_alignment_layer,
            'node_alignment_weight': self.node_alignment_weight,
            'node_alignment_dim': self.node_alignment_dim,
            'use_continuous_y': self.use_continuous_y,
            'y_embedding_dim': self.y_embedding_dim,
            'embeddings_dir': self.embeddings_dir,
            'align_y': self.align_y,
            'align_y_weight': self.align_y_weight,
            'align_y_dim': self.align_y_dim,
            'align_y_prod_layer': self.align_y_prod_layer,
            'align_y_react_layer': self.align_y_react_layer,
            'align_y_react_only': self.align_y_react_only,
            'react_cls_embedding_pattern': self.react_cls_embedding_pattern,
            'node_alignment_projector': self.node_alignment_projector_type,
            'node_alignment_edgegin_layers': self.node_alignment_edgegin_layers,
            'node_alignment_teacher_instance_norm': self.node_alignment_teacher_instance_norm,
        }
        self.save_hyperparameters(basic_hparams)

        self.start_epoch_time = None
        self.train_iterations = None
        self.val_iterations = None

        self.number_chain_steps_to_save = number_chain_steps_to_save
        self.log_every_steps = log_every_steps
        self.sample_every_val = sample_every_val
        self.samples_to_generate = samples_to_generate
        self.samples_to_save = samples_to_save
        self.samples_per_input = samples_per_input
        self.chains_to_save = chains_to_save

        self._reported_alignment_check = False

        # Align-y (RB-Align_y / legacy REPA-style) optional components
        self.alignment_mlp1 = None
        self.alignment_mlp2 = None
        self.weight_scheduler = None
        self.prod_embeddings_train_64 = None
        self.react_embeddings_train_64 = None
        self.prod_embeddings_val_64 = None
        self.react_embeddings_val_64 = None
        if self.align_y:
            self.alignment_mlp1 = AlignmentMLP(
                input_dim=hidden_dims['dy'], hidden_dims=[128, 128], output_dim=self.align_y_dim)
            self.alignment_mlp2 = AlignmentMLP(
                input_dim=hidden_dims['dy'], hidden_dims=[128, 128], output_dim=self.align_y_dim)
            self.weight_scheduler = WeightScheduler(
                max_steps=diffusion_steps, final_w=self.align_y_final_w)
            embeds = prepare_and_cache_embeddings(
                self.embeddings_dir,
                n_components=self.align_y_dim,
                force_recompute=False,
                include_nodes=False,
                include_cls=True,
            )
            self.prod_embeddings_train_64 = embeds.get('prod_train')
            self.react_embeddings_train_64 = embeds.get('react_train')
            self.prod_embeddings_val_64 = embeds.get('prod_val')
            self.react_embeddings_val_64 = embeds.get('react_val')

        if self.use_continuous_y and self.ydim_output > 0:
            self.react_cls_embeddings_train = self._load_react_cls_embeddings(self.y_embedding_dim, split='train')
            self.react_cls_embeddings_val = self._load_react_cls_embeddings(self.y_embedding_dim, split='val')
            if self.react_cls_embeddings_val.shape[1] != self.y_embedding_dim:
                raise RuntimeError(
                    'Validation react embedding dimension mismatch with training react embedding.')
            if self.ydim_output != self.y_embedding_dim:
                raise RuntimeError(
                    f'Dataset y output dim ({self.ydim_output}) does not match embedding dim ({self.y_embedding_dim}).')
        else:
            self.react_cls_embeddings_train = None
            self.react_cls_embeddings_val = None

        # Node-level alignment (RB-Align_X) optional components
        self.node_alignment_mlp = None
        self.node_alignment_projector = None
        self.react_node_embeddings_train = None
        self.react_node_embeddings_val = None
        if self.enable_node_alignment:
            self.node_alignment_mlp = AlignmentMLP(
                input_dim=hidden_dims['dx'], hidden_dims=[512, 512], output_dim=self.node_alignment_dim)
            if self.node_alignment_projector_type == "edgegin":
                self.node_alignment_projector = EdgeGINProjector(
                    node_dim=hidden_dims['dx'],
                    edge_attr_dim=self.Edim_output,
                    edge_hidden_dim=hidden_dims['de'],
                    out_dim=hidden_dims['dx'],
                    num_layers=self.node_alignment_edgegin_layers,
                )
            embeds = prepare_and_cache_embeddings(
                self.embeddings_dir,
                n_components=self.node_alignment_dim,
                force_recompute=False,
                include_nodes=True,
                include_cls=False,
            )
            if 'react_nodes_train' not in embeds or 'react_nodes_val' not in embeds:
                missing = [key for key in ['react_nodes_train', 'react_nodes_val'] if key not in embeds]
                raise RuntimeError(
                    f"Expected reactant node embeddings missing from prepare_and_cache_embeddings output: {missing}"
                )
            self.react_node_embeddings_train = embeds['react_nodes_train']
            self.react_node_embeddings_val = embeds['react_nodes_val']

    def _load_react_cls_embeddings(self, embedding_dim: int, split: str):
        """Load reactant pooled embeddings used as the continuous y token.

        Resolution order:
          0) If react_cls_embedding_pattern is set: use it (format keys: {dim}, {split})
          1) react_nodepool_{dim}_{split}.pt
          2) react_{dim}_{split}.pt
        """
        if self.react_cls_embedding_pattern:
            fname = self.react_cls_embedding_pattern.format(dim=embedding_dim, split=split)
            path = os.path.join(self.embeddings_dir, fname)
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Missing reactant token embedding file for split='{split}'. "
                    f"Tried (pattern): {path}"
                )
            tensor = torch.load(path, map_location="cpu")
            if not isinstance(tensor, torch.Tensor) or tensor.dim() != 2:
                raise RuntimeError(f"Expected a 2D tensor in {path}, but got {type(tensor)}.")
            if tensor.shape[1] != embedding_dim:
                raise RuntimeError(
                    f"Embedding dim mismatch in {path}: expected {embedding_dim}, got {tensor.shape[1]}."
                )
            return tensor.float()

        candidates = [
            os.path.join(self.embeddings_dir, f'react_nodepool_{embedding_dim}_{split}.pt'),
            os.path.join(self.embeddings_dir, f'react_{embedding_dim}_{split}.pt'),
        ]
        path = next((p for p in candidates if os.path.exists(p)), None)
        if path is None:
            raise FileNotFoundError(
                f"Missing reactant token embedding file for split='{split}'. "
                f"Tried: {', '.join(candidates)}"
            )

        tensor = torch.load(path, map_location='cpu')
        if not isinstance(tensor, torch.Tensor) or tensor.dim() != 2:
            raise RuntimeError(
                f'Expected a 2D tensor in {path}, but got {type(tensor)}.')
        if tensor.shape[1] != embedding_dim:
            raise RuntimeError(
                f'Embedding dim mismatch in {path}: expected {embedding_dim}, got {tensor.shape[1]}.')

        return tensor.float()

    def _gather_react_cls_embeddings(self, batch_indices, use_train_split: bool):
        store = self.react_cls_embeddings_train if use_train_split else self.react_cls_embeddings_val
        if store is None:
            raise RuntimeError('Reactant token embeddings are not loaded. Enable use_continuous_y and set y dim > 0.')
        idx = batch_indices.detach().to('cpu').long()
        if (idx < 0).any() or (idx >= len(store)).any():
            raise RuntimeError('Batch contains indices outside the available embedding range.')
        return store[idx].clone()

    def _init_random_normal_embeddings(self, batch_size: int, dtype, device):
        if self.ydim_output == 0:
            return torch.empty((batch_size, 0), dtype=dtype, device=device)
        return torch.randn((batch_size, self.y_embedding_dim), dtype=dtype, device=device)

    def _init_random_one_hot(self, batch_size: int, dtype, device):
        """Sample a random one-hot vector for each item in the batch (discrete y mode)."""
        if self.ydim_output == 0:
            return torch.empty((batch_size, 0), dtype=dtype, device=device)
        class_indices = torch.randint(self.ydim_output, (batch_size,), device=device)
        return F.one_hot(class_indices, num_classes=self.ydim_output).to(dtype=dtype)

    def _diffuse_y(self, y_0: torch.Tensor, y_target: torch.Tensor, alpha_bar_t: torch.Tensor) -> torch.Tensor:
        sqrt_alpha = torch.sqrt(alpha_bar_t.clamp_min(0.0)).view(-1, 1)
        sqrt_one_minus = torch.sqrt((1 - alpha_bar_t).clamp_min(0.0)).view(-1, 1)
        return sqrt_alpha * y_0 + sqrt_one_minus * y_target

    def _ddim_step_y(self, y_t: torch.Tensor, pred_y: torch.Tensor, alpha_t_bar: torch.Tensor, alpha_s_bar: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        flipped_alpha_t = (1 - alpha_t_bar).clamp(0.0, 1.0)
        flipped_alpha_s = (1 - alpha_s_bar).clamp(0.0, 1.0)
        sqrt_alpha_t = torch.sqrt(flipped_alpha_t).view(-1, 1)
        sqrt_alpha_s = torch.sqrt(flipped_alpha_s).view(-1, 1)
        sqrt_one_minus_t = torch.sqrt((1 - flipped_alpha_t).clamp_min(0.0)).view(-1, 1)
        sqrt_one_minus_s = torch.sqrt((1 - flipped_alpha_s).clamp_min(0.0)).view(-1, 1)

        y_0 = (y_t - sqrt_one_minus_t * pred_y) / (sqrt_alpha_t + eps)
        return sqrt_alpha_s * y_0 + sqrt_one_minus_s * pred_y

    def compute_alignment_loss(self, layer2_y, layer4_y, batch_indices, current_step):
        """Compute legacy align-y loss (cosine distance to teacher embeddings).

        This mirrors the historical REPA-style objective that aligns intermediate y representations
        to PCA(whiten)->L2 teacher embeddings for product (layer2) and reactant (layer4).
        """
        if self.alignment_mlp1 is None or self.alignment_mlp2 is None:
            raise RuntimeError("align_y is disabled but compute_alignment_loss was called.")
        if self.prod_embeddings_train_64 is None or self.react_embeddings_train_64 is None:
            raise RuntimeError("Align-y targets are not loaded. Check embeddings_dir and align_y settings.")
        if self.prod_embeddings_val_64 is None or self.react_embeddings_val_64 is None:
            raise RuntimeError("Align-y validation targets are not loaded. Check embeddings_dir and align_y settings.")

        batch_indices_cpu = batch_indices.detach().to("cpu").long().view(-1)

        if self.weight_scheduler is not None:
            mlp1_weight, mlp2_weight, w = self.weight_scheduler.get_weights(current_step)
        else:
            mlp1_weight, mlp2_weight, w = 1.0, 1.0, 0.0

        if self.training:
            prod_emb = self.prod_embeddings_train_64[batch_indices_cpu].to(layer2_y.device)
            react_emb = self.react_embeddings_train_64[batch_indices_cpu].to(layer4_y.device)
        else:
            prod_emb = self.prod_embeddings_val_64[batch_indices_cpu].to(layer2_y.device)
            react_emb = self.react_embeddings_val_64[batch_indices_cpu].to(layer4_y.device)

        mlp1_output = F.normalize(self.alignment_mlp1(layer2_y), dim=-1, eps=1e-8)
        mlp2_output = F.normalize(self.alignment_mlp2(layer4_y), dim=-1, eps=1e-8)

        mlp2_loss = 1 - F.cosine_similarity(mlp2_output, react_emb, dim=-1).mean()
        if self.align_y_react_only:
            mlp1_loss = torch.zeros_like(mlp2_loss)
            total_alignment_loss = mlp2_loss
        else:
            mlp1_loss = 1 - F.cosine_similarity(mlp1_output, prod_emb, dim=-1).mean()
            total_alignment_loss = mlp1_weight * mlp1_loss + mlp2_weight * mlp2_loss
        return mlp1_loss, mlp2_loss, total_alignment_loss, w

    def _prepare_reactant_node_alignment_targets(
        self,
        batch_indices: torch.Tensor,
        node_mask: torch.Tensor,
        reactant_X: torch.Tensor,
        reactant_order: torch.Tensor,
        ref_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Prepare padded teacher node targets and valid mask for node-level alignment.

        Returns:
          - padded_targets: [bs, n, node_alignment_dim] (zeros at dummy/padded nodes)
          - valid_mask: [bs, n] float mask for non-dummy nodes
        """
        if self.training and self.react_node_embeddings_train is None:
            raise RuntimeError(
                "Training reactant node embeddings not loaded. Ensure prepare_and_cache_embeddings provides them."
            )
        if (not self.training) and self.react_node_embeddings_val is None:
            raise RuntimeError(
                "Validation reactant node embeddings not loaded. Ensure prepare_and_cache_embeddings provides them."
            )
        if reactant_order is None:
            raise RuntimeError("Reactant order tensor is required for node alignment but was None.")

        batch_indices_cpu = batch_indices.detach().to("cpu").long().view(-1)
        target_store = self.react_node_embeddings_train if self.training else self.react_node_embeddings_val

        device = ref_tensor.device
        reactant_order = reactant_order.to(device=device, dtype=torch.long)

        reactant_X = reactant_X.detach().to(device)
        dummy_indicator = (reactant_X[..., -1] > 0.5).float()
        valid_mask = node_mask.float() * (1.0 - dummy_indicator)

        bs, max_nodes = ref_tensor.shape[:2]
        padded_targets = ref_tensor.new_zeros((bs, max_nodes, self.node_alignment_dim))
        alignment_checks: list[bool] = []

        for batch_pos, idx in enumerate(batch_indices_cpu):
            idx_int = idx.item()
            if idx_int < 0 or idx_int >= len(target_store):
                raise RuntimeError(f"Node embedding missing for sample idx={idx_int}.")

            target_tensor = target_store[idx_int]
            if target_tensor is None:
                raise RuntimeError(f"Node embedding for sample idx={idx_int} is None.")

            num_valid_nodes = int(valid_mask[batch_pos].sum().item())
            if target_tensor.shape[0] != num_valid_nodes:
                raise RuntimeError(
                    f"Node count mismatch for idx={idx_int}: "
                    f"graph nodes (non-dummy)={num_valid_nodes}, embedding nodes={target_tensor.shape[0]}."
                )

            if target_tensor.shape[1] != self.node_alignment_dim:
                raise RuntimeError(
                    f"Node embedding dimension mismatch for idx={idx_int}: "
                    f"expected {self.node_alignment_dim}, got {target_tensor.shape[1]}."
                )

            mask_positions = valid_mask[batch_pos].nonzero(as_tuple=False).view(-1)
            rdkit_order = reactant_order[batch_pos, mask_positions].to("cpu")

            if rdkit_order.numel() != num_valid_nodes:
                raise RuntimeError(
                    f"RDKit mapping size mismatch for idx={idx_int}: "
                    f"expected {num_valid_nodes}, got {rdkit_order.numel()}."
                )
            if (rdkit_order < 0).any():
                raise RuntimeError(
                    f"Invalid RDKit index detected for idx={idx_int}; found negative indices in reactant_order."
                )
            if rdkit_order.numel() > 0 and rdkit_order.max().item() >= target_tensor.shape[0]:
                raise RuntimeError(
                    f"RDKit index out of bounds for idx={idx_int}: max index {rdkit_order.max().item()}, "
                    f"embedding length {target_tensor.shape[0]}."
                )

            reordered_target = target_tensor[rdkit_order].to(device)
            padded_targets[batch_pos, mask_positions[:num_valid_nodes], :] = reordered_target

            if not self._reported_alignment_check:
                sorted_order = torch.sort(rdkit_order)[0]
                expected = torch.arange(num_valid_nodes, dtype=torch.long)
                alignment_checks.append(bool(torch.equal(sorted_order, expected)))

        if (not self._reported_alignment_check) and alignment_checks:
            if all(alignment_checks):
                print("Node alignment check: good")
            else:
                print("Node alignment check: bad")
            self._reported_alignment_check = True

        return padded_targets, valid_mask

    def _instance_norm_teacher_targets(
        self,
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
        reactant_E: torch.Tensor,
        eps: float = 1e-5,
    ) -> torch.Tensor:
        """Per-molecule instance normalization on teacher atom embeddings (\\ours).

        We normalize targets within each connected component of the ground-truth reactant graph.
        Components with <=1 valid atom are left unchanged.
        """
        if targets.numel() == 0:
            return targets

        bs, max_nodes, _ = targets.shape
        out = targets.clone()

        # bond present if edge type != 0 ("no bond")
        for b in range(bs):
            node_idx = valid_mask[b].nonzero(as_tuple=False).view(-1)
            if node_idx.numel() <= 1:
                continue

            n = int(node_idx.numel())
            bond_mask = reactant_E[b].argmax(dim=-1) != 0  # [max_nodes, max_nodes]
            sub_adj = bond_mask.index_select(0, node_idx).index_select(1, node_idx).detach().to("cpu")

            comp_id = [-1] * n
            cur = 0
            for start in range(n):
                if comp_id[start] != -1:
                    continue
                stack = [start]
                comp_id[start] = cur
                while stack:
                    v = stack.pop()
                    neigh = sub_adj[v].nonzero(as_tuple=False).view(-1).tolist()
                    for u in neigh:
                        if comp_id[u] == -1:
                            comp_id[u] = cur
                            stack.append(u)
                cur += 1

            for cid in range(cur):
                comp_nodes = [i for i, c in enumerate(comp_id) if c == cid]
                if len(comp_nodes) <= 1:
                    continue
                global_nodes = node_idx[torch.tensor(comp_nodes, device=node_idx.device, dtype=torch.long)]
                t = out[b, global_nodes, :]
                mean = t.mean(dim=0, keepdim=True)
                var = t.var(dim=0, unbiased=False, keepdim=True)
                out[b, global_nodes, :] = (t - mean) / torch.sqrt(var + eps)

        return out

    def _edgegin_project_nodes(
        self,
        layer_X: torch.Tensor,
        layer_E: torch.Tensor,
        reactant_E: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.node_alignment_projector is None:
            raise RuntimeError("EdgeGIN projector requested but node_alignment_projector is not initialized.")

        node_mask_bool = node_mask.bool()
        node_counts = node_mask_bool.sum(dim=1).detach().to("cpu").long().tolist()

        # Flatten valid (non-padded) nodes across the batch into one disconnected graph.
        x_all = layer_X[node_mask_bool]

        edges: list[torch.Tensor] = []
        edge_inputs: list[torch.Tensor] = []
        offset = 0
        for b, n in enumerate(node_counts):
            n = int(n)
            if n <= 1:
                offset += n
                continue
            bond_mask = reactant_E[b, :n, :n, :].argmax(dim=-1) != 0  # [n, n]
            edge_index = bond_mask.nonzero(as_tuple=False).t().contiguous()
            if edge_index.numel() == 0:
                offset += n
                continue
            u, v = edge_index[0], edge_index[1]
            bond_onehot = reactant_E[b, u, v, :].float()
            edge_hidden = layer_E[b, u, v, :]
            edge_input = torch.cat([bond_onehot, edge_hidden], dim=-1)

            edges.append(edge_index + offset)
            edge_inputs.append(edge_input)
            offset += n

        if edges:
            edge_index_all = torch.cat(edges, dim=1)
            edge_input_all = torch.cat(edge_inputs, dim=0)
            x_struct_all = self.node_alignment_projector(x_all, edge_index_all, edge_input_all)
        else:
            x_struct_all = x_all

        # Restore to padded [bs, max_nodes, dx]
        bs, max_nodes, dx = layer_X.shape
        out = layer_X.new_zeros((bs, max_nodes, dx))
        offset = 0
        for b, n in enumerate(node_counts):
            n = int(n)
            if n > 0:
                out[b, :n, :] = x_struct_all[offset : offset + n, :]
            offset += n

        return out

    def compute_reactant_alignment_loss(self, layer_X, batch_indices, node_mask, reactant_X, reactant_order):
        """
        Compute node-level alignment loss between transformer node embeddings and pre-computed reactant targets.

        Args:
            layer_X: Tensor of shape (bs, n, dx) from the selected transformer layer.
            batch_indices: Tensor of shape (bs,) with dataset indices.
            node_mask: Tensor of shape (bs, n) indicating nodes kept after padding.
            reactant_X: Tensor of shape (bs, n, d_in) with original reactant features (used to detect dummy nodes).
            reactant_order: Tensor of shape (bs, n) mapping dataset node positions to RDKit atom order.

        Returns:
            tuple: (loss, cos_mean) where loss is a scalar tensor and cos_mean is the mean cosine similarity.
        """
        if layer_X is None:
            raise RuntimeError("layer_X is required for node alignment but was None.")

        padded_targets, valid_mask = self._prepare_reactant_node_alignment_targets(
            batch_indices=batch_indices,
            node_mask=node_mask,
            reactant_X=reactant_X,
            reactant_order=reactant_order,
            ref_tensor=layer_X,
        )

        pred = self.node_alignment_mlp(layer_X)
        pred_norm = F.normalize(pred, dim=-1, eps=1e-8)
        target_norm = F.normalize(padded_targets, dim=-1, eps=1e-8)

        cos = (pred_norm * target_norm).sum(dim=-1)
        mask = valid_mask

        aligned = (1 - cos) * mask
        denom = mask.sum()
        if denom.item() == 0:
            raise RuntimeError("Node mask has zero valid entries; cannot compute node alignment loss.")
        loss = aligned.sum() / (denom + 1e-8)
        cos_mean = (cos * mask).sum() / (denom + 1e-8)

        return loss, cos_mean

    def compute_reactant_alignment_loss_edgegin(
        self,
        layer_X: torch.Tensor,
        layer_E: torch.Tensor,
        reactant_E: torch.Tensor,
        batch_indices: torch.Tensor,
        node_mask: torch.Tensor,
        reactant_X: torch.Tensor,
        reactant_order: torch.Tensor,
    ):
        if layer_X is None or layer_E is None:
            raise RuntimeError("layer_X and layer_E are required for EdgeGIN node--edge alignment.")
        if self.node_alignment_mlp is None:
            raise RuntimeError("node_alignment_mlp is not initialized.")
        if self.node_alignment_projector is None:
            raise RuntimeError("node_alignment_projector is not initialized (set node_alignment_projector: edgegin).")

        padded_targets, valid_mask = self._prepare_reactant_node_alignment_targets(
            batch_indices=batch_indices,
            node_mask=node_mask,
            reactant_X=reactant_X,
            reactant_order=reactant_order,
            ref_tensor=layer_X,
        )
        if self.node_alignment_teacher_instance_norm:
            padded_targets = self._instance_norm_teacher_targets(
                targets=padded_targets,
                valid_mask=valid_mask,
                reactant_E=reactant_E,
            )

        struct_X = self._edgegin_project_nodes(
            layer_X=layer_X,
            layer_E=layer_E,
            reactant_E=reactant_E,
            node_mask=node_mask,
        )

        pred = self.node_alignment_mlp(struct_X)
        pred_norm = F.normalize(pred, dim=-1, eps=1e-8)
        target_norm = F.normalize(padded_targets, dim=-1, eps=1e-8)

        cos = (pred_norm * target_norm).sum(dim=-1)
        mask = valid_mask
        aligned = (1 - cos) * mask
        denom = mask.sum()
        if denom.item() == 0:
            raise RuntimeError("Node mask has zero valid entries; cannot compute node alignment loss.")
        loss = aligned.sum() / (denom + 1e-8)
        cos_mean = (cos * mask).sum() / (denom + 1e-8)
        return loss, cos_mean

    def configure_optimizers(self):
        params = list(self.model.parameters())
        if self.alignment_mlp1 is not None:
            params += list(self.alignment_mlp1.parameters())
        if self.alignment_mlp2 is not None:
            params += list(self.alignment_mlp2.parameters())
        if self.node_alignment_mlp is not None:
            params += list(self.node_alignment_mlp.parameters())
        if self.node_alignment_projector is not None:
            params += list(self.node_alignment_projector.parameters())
        return torch.optim.AdamW(
            params=params,
            lr=self.lr,
            weight_decay=self.weight_decay,
            amsgrad=True,
        )

    def on_train_epoch_start(self):
        self.train_loss.reset()
        self.train_metrics.reset()

    def process_and_forward(self, data, return_intermediate_outputs=False):
        # Getting graphs of reactants (target) and product (context)
        reactants, r_node_mask = utils.to_dense(
            data.x, data.edge_index, data.edge_attr, data.batch)
        reactants = reactants.mask(r_node_mask)
        if self.ydim_output > 0:
            if self.use_continuous_y:
                embeddings = self._gather_react_cls_embeddings(
                    batch_indices=data.idx, use_train_split=self.training)
                reactants.y = embeddings.to(reactants.X.device)
            else:
                if not hasattr(data, 'y') or data.y.numel() == 0:
                    raise RuntimeError(
                        "Discrete y is enabled (ydim_output > 0, use_continuous_y=False) "
                        "but the batch does not contain y targets."
                    )
                reactants.y = data.y.to(reactants.X.device)

        product, p_node_mask = utils.to_dense(
            data.p_x, data.p_edge_index, data.p_edge_attr, data.batch)
        product = product.mask(p_node_mask)
        if self.ydim_output > 0:
            if self.use_continuous_y:
                product.y = self._init_random_normal_embeddings(
                    batch_size=product.X.size(0),
                    dtype=product.X.dtype,
                    device=product.X.device,
                )
            else:
                product.y = self._init_random_one_hot(
                    batch_size=product.X.size(0),
                    dtype=product.X.dtype,
                    device=product.X.device,
                )

        assert torch.allclose(r_node_mask, p_node_mask)
        node_mask = r_node_mask

        # Getting noisy data
        # Note that here products and reactants are swapped
        noisy_data = self.apply_noise(
            X=product.X, E=product.E, y=product.y,
            X_T=reactants.X, E_T=reactants.E, y_T=reactants.y,
            node_mask=node_mask,
        )

        # Computing extra features + context and making predictions
        context = product.clone() if self.use_context else None
        extra_data = self.compute_extra_data(noisy_data, context=context)

        if return_intermediate_outputs:
            pred, intermediate_outputs = self.forward(
                noisy_data, extra_data, node_mask, return_intermediate_outputs=True)
        else:
            pred = self.forward(noisy_data, extra_data, node_mask)
            intermediate_outputs = None

        # Masking unchanged part
        if self.fix_product_nodes:
            fixed_nodes = (product.X[..., -1] == 0).unsqueeze(-1)
            modifiable_nodes = (product.X[..., -1] == 1).unsqueeze(-1)
            assert torch.all(fixed_nodes | modifiable_nodes)
            pred.X = pred.X * modifiable_nodes + product.X * fixed_nodes
            pred.X = pred.X * node_mask.unsqueeze(-1)

        if return_intermediate_outputs:
            return reactants, product, pred, node_mask, noisy_data, context, intermediate_outputs
        return reactants, product, pred, node_mask, noisy_data, context

    def training_step(self, data, i):
        # Get intermediate outputs for alignment
        reactants, product, pred, node_mask, noisy_data, _, intermediate_outputs = self.process_and_forward(
            data, return_intermediate_outputs=True)

        if self.loss_type == 'vlb':
            main_loss_dict = self.compute_training_VLB(
                reactants=reactants,
                pred=pred,
                node_mask=node_mask,
                noisy_data=noisy_data,
                i=i,
            )
        else:
            main_loss_dict = self.compute_training_CE_loss_and_metrics(
                reactants=reactants, pred=pred, i=i)

        main_loss = main_loss_dict['loss']
        total_loss = main_loss

        # Align-y loss (legacy REPA / RB-Align_y)
        if self.align_y and self.align_y_weight > 0 and intermediate_outputs:
            prod_key = f'layer_{self.align_y_prod_layer}_y'
            react_key = f'layer_{self.align_y_react_layer}_y'
            if prod_key in intermediate_outputs and react_key in intermediate_outputs:
                batch_indices = data.idx
                current_step = noisy_data['t_int'].squeeze().max().item()
                mlp1_loss, mlp2_loss, total_alignment_loss, w = self.compute_alignment_loss(
                    intermediate_outputs[prod_key],
                    intermediate_outputs[react_key],
                    batch_indices=batch_indices,
                    current_step=current_step,
                )
                total_loss = total_loss + self.align_y_weight * total_alignment_loss

                if i % self.log_every_steps == 0:
                    self.log('alignment/mlp1_loss', mlp1_loss.detach())
                    self.log('alignment/mlp2_loss', mlp2_loss.detach())
                    self.log('alignment/total_loss', total_alignment_loss.detach())
                    self.log('alignment/weight_w', w)

        # Node alignment loss (RB-Align_X)
        if self.enable_node_alignment and intermediate_outputs:
            layer_key = f'layer_{self.node_alignment_layer}_X'
            if layer_key in intermediate_outputs:
                batch_indices = data.idx
                if not hasattr(data, 'reactant_order'):
                    raise RuntimeError(
                        "Batch is missing 'reactant_order'. "
                        "Disable node alignment (node_alignment_weight: 0) or regenerate processed data."
                    )
                reactant_order_dense, _ = to_dense_batch(
                    data.reactant_order.view(-1, 1),
                    data.batch,
                    fill_value=-1,
                )
                reactant_order_dense = reactant_order_dense.squeeze(-1)
                if self.node_alignment_projector_type == "edgegin":
                    layer_key_E = f'layer_{self.node_alignment_layer}_E'
                    if layer_key_E not in intermediate_outputs:
                        raise RuntimeError(
                            f"Missing intermediate edge features '{layer_key_E}'. "
                            "Ensure GraphTransformer is called with include_intermediate_E=True."
                        )
                    node_alignment_loss, cos_mean = self.compute_reactant_alignment_loss_edgegin(
                        layer_X=intermediate_outputs[layer_key],
                        layer_E=intermediate_outputs[layer_key_E],
                        reactant_E=reactants.E,
                        batch_indices=batch_indices,
                        node_mask=node_mask,
                        reactant_X=reactants.X,
                        reactant_order=reactant_order_dense,
                    )
                else:
                    node_alignment_loss, cos_mean = self.compute_reactant_alignment_loss(
                        layer_X=intermediate_outputs[layer_key],
                        batch_indices=batch_indices,
                        node_mask=node_mask,
                        reactant_X=reactants.X,
                        reactant_order=reactant_order_dense,
                    )

                total_loss = total_loss + self.node_alignment_weight * node_alignment_loss

                if i % self.log_every_steps == 0:
                    self.log('node_alignment/loss', node_alignment_loss.detach())
                    self.log('node_alignment/cos_mean', cos_mean.detach())

        if i % self.log_every_steps == 0:
            self.log('train/total_combined_loss', total_loss.detach())

        return {'loss': total_loss}

    def compute_training_CE_loss_and_metrics(self, reactants, pred, i):
        if self.use_continuous_y and self.ydim_output > 0:
            empty_true_y = reactants.y.new_zeros((reactants.y.size(0), 0))
            empty_pred_y = pred.y.new_zeros((pred.y.size(0), 0))
        else:
            empty_true_y = reactants.y
            empty_pred_y = pred.y

        loss = self.train_loss(
            masked_pred_X=pred.X,
            masked_pred_E=pred.E,
            pred_y=empty_pred_y,
            true_X=reactants.X,
            true_E=reactants.E,
            true_y=empty_true_y,
        )
        self.train_metrics(
            masked_pred_X=pred.X,
            masked_pred_E=pred.E,
            true_X=reactants.X,
            true_E=reactants.E,
        )

        if self.use_continuous_y and self.ydim_output > 0:
            mse_y = F.mse_loss(pred.y, reactants.y)
            loss = loss + self.lambda_train[1] * mse_y
            self.log(
                'train/y_mse',
                mse_y.detach(),
                on_step=True,
                on_epoch=True,
                prog_bar=False,
                batch_size=reactants.y.size(0),
            )

        if i % self.log_every_steps == 0:
            self.log(f'train_loss/batch_CE', loss.detach())
            for metric_name, metric in self.train_loss.compute_metrics().items():
                self.log(f'train_loss/{metric_name}', metric)
            for metric_name, metric in self.train_metrics.compute_metrics().items():
                self.log(f'train_detailed/{metric_name}/train', metric)

            self.train_loss.reset()
            self.train_metrics.reset()

        return {'loss': loss}

    def compute_validation_CE_loss(self, reactants, pred, i):
        if self.use_continuous_y and self.ydim_output > 0:
            empty_true_y = reactants.y.new_zeros((reactants.y.size(0), 0))
            empty_pred_y = pred.y.new_zeros((pred.y.size(0), 0))
        else:
            empty_true_y = reactants.y
            empty_pred_y = pred.y

        loss = self.val_loss(
            masked_pred_X=pred.X,
            masked_pred_E=pred.E,
            pred_y=empty_pred_y,
            true_X=reactants.X,
            true_E=reactants.E,
            true_y=empty_true_y,
        )

        if self.use_continuous_y and self.ydim_output > 0:
            mse_y = F.mse_loss(pred.y, reactants.y)
            loss = loss + self.lambda_train[1] * mse_y
            self.log(
                'val/y_mse',
                mse_y.detach(),
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                batch_size=reactants.y.size(0),
            )

        if i % self.log_every_steps == 0:
            self.log(f'val_loss/batch_CE', loss.detach())
            for metric_name, metric in self.val_loss.compute_metrics().items():
                self.log(f'val_loss/{metric_name}', metric)

            self.train_loss.reset()
            self.train_metrics.reset()

        return {'loss': loss}

    def compute_training_VLB(self, reactants, pred, node_mask, noisy_data, i):
        z_t = utils.PlaceHolder(
            X=noisy_data['X_t'], E=noisy_data['E_t'], y=noisy_data['y_t'])
        z_T_true = reactants
        z_T_pred = pred
        t = noisy_data['t']

        true_pX, true_pE = self.compute_q_zs_given_q_zt(
            z_t, z_T_true, node_mask, t=t)
        pred_pX, pred_pE = self.compute_p_zs_given_p_zt(
            z_t, z_T_pred, node_mask, t=t)

        loss = self.train_loss(
            masked_pred_X=pred_pX,
            masked_pred_E=pred_pE,
            true_X=true_pX,
            true_E=true_pE,
        )
        if self.use_continuous_y and self.ydim_output > 0:
            mse_y = F.mse_loss(pred.y, reactants.y)
            loss = loss + self.lambda_train[1] * mse_y
            self.log(
                'train/y_mse',
                mse_y.detach(),
                on_step=True,
                on_epoch=True,
                prog_bar=False,
                batch_size=reactants.y.size(0),
            )
        if i % self.log_every_steps == 0:
            self.log(f'train_loss/batch_CE', loss.detach())
            for metric_name, metric in self.train_loss.compute_metrics().items():
                self.log(f'train_loss/{metric_name}', metric)

            self.train_loss.reset()

        return {'loss': loss}

    def compute_validation_VLB(self, reactants, pred, node_mask, noisy_data, i):
        z_t = utils.PlaceHolder(
            X=noisy_data['X_t'], E=noisy_data['E_t'], y=noisy_data['y_t'])
        z_T_true = reactants
        z_T_pred = pred
        t = noisy_data['t']

        true_pX, true_pE = self.compute_q_zs_given_q_zt(
            z_t, z_T_true, node_mask, t=t)
        pred_pX, pred_pE = self.compute_p_zs_given_p_zt(
            z_t, z_T_pred, node_mask, t=t)

        loss = self.val_loss(
            masked_pred_X=pred_pX,
            masked_pred_E=pred_pE,
            true_X=true_pX,
            true_E=true_pE,
        )
        if self.use_continuous_y and self.ydim_output > 0:
            mse_y = F.mse_loss(pred.y, reactants.y)
            loss = loss + self.lambda_train[1] * mse_y
            self.log(
                'val/y_mse',
                mse_y.detach(),
                on_step=False,
                on_epoch=True,
                prog_bar=False,
                batch_size=reactants.y.size(0),
            )
        if i % self.log_every_steps == 0:
            self.log(f'val_loss/batch_CE', loss.detach())
            for metric_name, metric in self.train_loss.compute_metrics().items():
                self.log(f'val_loss/{metric_name}', metric)

            self.train_loss.reset()

        return {'loss': loss}

    def on_validation_epoch_start(self) -> None:
        self.val_loss.reset()
        self.sampling_metrics.reset()

    def validation_step(self, data, i):
        reactants, product, pred, node_mask, noisy_data, context, intermediate_outputs = self.process_and_forward(
            data, return_intermediate_outputs=True)

        # Align-y validation logging
        if self.align_y and self.align_y_weight > 0 and intermediate_outputs:
            prod_key = f'layer_{self.align_y_prod_layer}_y'
            react_key = f'layer_{self.align_y_react_layer}_y'
            if prod_key in intermediate_outputs and react_key in intermediate_outputs:
                try:
                    batch_indices = data.idx
                    current_step = noisy_data['t_int'].squeeze().max().item()
                    mlp1_loss, mlp2_loss, total_alignment_loss, w = self.compute_alignment_loss(
                        intermediate_outputs[prod_key],
                        intermediate_outputs[react_key],
                        batch_indices=batch_indices,
                        current_step=current_step,
                    )
                    if i % self.log_every_steps == 0:
                        self.log('val_alignment/mlp1_loss', mlp1_loss.detach())
                        self.log('val_alignment/mlp2_loss', mlp2_loss.detach())
                        self.log('val_alignment/total_loss', total_alignment_loss.detach())
                        self.log('val_alignment/weight_w', w)
                except Exception as e:
                    print(f"Warning: could not compute validation alignment loss: {e}")

        # Node alignment validation logging
        if self.enable_node_alignment and intermediate_outputs:
            layer_key = f'layer_{self.node_alignment_layer}_X'
            if layer_key in intermediate_outputs:
                batch_indices = data.idx
                if not hasattr(data, 'reactant_order'):
                    raise RuntimeError(
                        "Batch is missing 'reactant_order'. "
                        "Disable node alignment (node_alignment_weight: 0) or regenerate processed data."
                    )
                reactant_order_dense, _ = to_dense_batch(
                    data.reactant_order.view(-1, 1),
                    data.batch,
                    fill_value=-1,
                )
                reactant_order_dense = reactant_order_dense.squeeze(-1)
                if self.node_alignment_projector_type == "edgegin":
                    layer_key_E = f'layer_{self.node_alignment_layer}_E'
                    if layer_key_E not in intermediate_outputs:
                        raise RuntimeError(
                            f"Missing intermediate edge features '{layer_key_E}'. "
                            "Ensure GraphTransformer is called with include_intermediate_E=True."
                        )
                    node_alignment_loss, cos_mean = self.compute_reactant_alignment_loss_edgegin(
                        layer_X=intermediate_outputs[layer_key],
                        layer_E=intermediate_outputs[layer_key_E],
                        reactant_E=reactants.E,
                        batch_indices=batch_indices,
                        node_mask=node_mask,
                        reactant_X=reactants.X,
                        reactant_order=reactant_order_dense,
                    )
                else:
                    node_alignment_loss, cos_mean = self.compute_reactant_alignment_loss(
                        layer_X=intermediate_outputs[layer_key],
                        batch_indices=batch_indices,
                        node_mask=node_mask,
                        reactant_X=reactants.X,
                        reactant_order=reactant_order_dense,
                    )
                if i % self.log_every_steps == 0:
                    self.log('val_node_alignment/loss', node_alignment_loss.detach())
                    self.log('val_node_alignment/cos_mean', cos_mean.detach())

        if self.loss_type == 'vlb':
            return self.compute_validation_VLB(
                reactants=reactants,
                pred=pred,
                node_mask=node_mask,
                noisy_data=noisy_data,
                i=i,
            )
        else:
            return self.compute_validation_CE_loss(reactants=reactants, pred=pred, i=i)

    def on_validation_epoch_end(self):
        print(
            f"Validation end at Epoch {self.current_epoch}: Performing sampling and metric calculation...")

        self.sample()

        self.trainer.save_checkpoint(
            os.path.join(self.checkpoints_dir, 'last.ckpt'))

    def save_accuracy_checkpoints(self):
        """Save checkpoints based on accuracy metrics after sampling"""
        try:
            # Get current metrics from the logged values
            logged_metrics = self.trainer.logged_metrics

            if 'top_1_accuracy' in logged_metrics:
                top_1_acc = logged_metrics['top_1_accuracy'].item()
                top_1_dir = os.path.join(
                    self.checkpoints_dir, 'top_1_accuracy')
                os.makedirs(top_1_dir, exist_ok=True)

                checkpoint_path = os.path.join(
                    top_1_dir, f'{self.current_epoch:03d}_{top_1_acc:.3f}.ckpt')
                self.trainer.save_checkpoint(checkpoint_path)

            if 'top_5_accuracy' in logged_metrics:
                top_5_acc = logged_metrics['top_5_accuracy'].item()
                top_5_dir = os.path.join(
                    self.checkpoints_dir, 'top_5_accuracy')
                os.makedirs(top_5_dir, exist_ok=True)

                checkpoint_path = os.path.join(
                    top_5_dir, f'{self.current_epoch:03d}_{top_5_acc:.3f}.ckpt')
                self.trainer.save_checkpoint(checkpoint_path)

        except Exception as e:
            print(f"Warning: Could not save accuracy-based checkpoints: {e}")

    def sample(self):
        samples_left_to_generate = self.samples_to_generate
        samples_left_to_save = self.samples_to_save
        chains_left_to_save = self.chains_to_save

        samples = []
        grouped_samples = []
        grouped_scores = []
        ground_truth = []

        ident = 0
        print(f'Sampling epoch={self.current_epoch}')

        dataloader = self.trainer.datamodule.val_dataloader()
        for data in tqdm(dataloader, total=samples_left_to_generate // dataloader.batch_size):
            if samples_left_to_generate <= 0:
                break

            data = data.to(self.device)
            bs = len(data.batch.unique())
            to_generate = bs
            to_save = min(samples_left_to_save, bs)
            chains_save = min(chains_left_to_save, bs)
            batch_groups = []
            batch_scores = []
            for sample_idx in range(self.samples_per_input):
                molecule_list, true_molecule_list, products_list, scores, _, _, _ = self.sample_batch(
                    data=data,
                    batch_id=ident,
                    batch_size=to_generate,
                    save_final=to_save,
                    keep_chain=chains_save,
                    number_chain_steps_to_save=self.number_chain_steps_to_save,
                    sample_idx=sample_idx,
                )
                samples.extend(molecule_list)
                batch_groups.append(molecule_list)
                batch_scores.append(scores)
                if sample_idx == 0:
                    ground_truth.extend(true_molecule_list)

            ident += to_generate
            samples_left_to_save -= to_save
            samples_left_to_generate -= to_generate
            chains_left_to_save -= chains_save

            # Regrouping sampled reactants for computing top-N accuracy
            for mol_idx_in_batch in range(bs):
                mol_samples_group = []
                mol_scores_group = []
                for batch_group, scores_group in zip(batch_groups, batch_scores):
                    mol_samples_group.append(batch_group[mol_idx_in_batch])
                    mol_scores_group.append(scores_group[mol_idx_in_batch])

                assert len(mol_samples_group) == self.samples_per_input
                grouped_samples.append(mol_samples_group)
                grouped_scores.append(mol_scores_group)

        to_log = compute_retrosynthesis_metrics(
            grouped_samples=grouped_samples,
            ground_truth=ground_truth,
            atom_decoder=self.dataset_info.atom_decoder,
            grouped_scores=grouped_scores,
        )
        # Match the metric names used by the checkpoint callbacks in train.py.
        if 'Top-1 accuracy' in to_log:
            to_log['top_1_accuracy'] = to_log.pop('Top-1 accuracy')
        if 'Top-5 accuracy' in to_log:
            to_log['top_5_accuracy'] = to_log.pop('Top-5 accuracy')
        for metric_name, metric in to_log.items():
            self.log(metric_name, metric)

        to_log = self.sampling_metrics(samples)
        for metric_name, metric in to_log.items():
            self.log(metric_name, metric)

        self.sampling_metrics.reset()

    def apply_noise(self, X, E, y, X_T, E_T, y_T, node_mask):
        # Sample a timestep t.
        # When evaluating, the loss for t=0 is computed separately
        lowest_t = 0 if self.training else 1
        t_int = torch.randint(
            lowest_t, self.T + 1, size=(X.size(0), 1), device=X.device).float()  # (bs, 1)
        s_int = t_int - 1

        t_float = t_int / self.T
        s_float = s_int / self.T

        # beta_t and alpha_s_bar are used for denoising/loss computation
        beta_t = self.noise_schedule(t_normalized=t_float)  # (bs, 1)
        alpha_s_bar = self.noise_schedule.get_alpha_bar(
            t_normalized=s_float)  # (bs, 1)
        alpha_t_bar = self.noise_schedule.get_alpha_bar(
            t_normalized=t_float)  # (bs, 1)

        Qtb = self.transition_model.get_Qt_bar(
            alpha_bar_t=alpha_t_bar,
            X_T=X_T,
            E_T=E_T,
            y_T=y_T,
            node_mask=node_mask,
            device=self.device,
        )  # (bs, n, dx_in, dx_out), (bs, n, n, de_in, de_out)

        assert (len(Qtb.X.shape) == 4 and len(Qtb.E.shape) == 5)
        assert (abs(Qtb.X.sum(dim=3) - 1.) < 1e-4).all(), Qtb.X.sum(dim=3) - 1
        assert (abs(Qtb.E.sum(dim=4) - 1.) < 1e-4).all()

        probX = (X.unsqueeze(-2) @ Qtb.X).squeeze(-2)  # (bs, n, dx_out)
        probE = (E.unsqueeze(-2) @ Qtb.E).squeeze(-2)  # (bs, n, n, de_out)

        sampled_t = diffusion_utils.sample_discrete_features(
            probX=probX, probE=probE, node_mask=node_mask)

        X_t = F.one_hot(sampled_t.X, num_classes=self.Xdim_output).type_as(X)
        E_t = F.one_hot(sampled_t.E, num_classes=self.Edim_output).type_as(X)
        assert (X.shape == X_t.shape) and (E.shape == E_t.shape)

        if self.use_continuous_y and self.ydim_output > 0:
            y_t = self._diffuse_y(y, y_T, alpha_t_bar)
        elif self.ydim_output > 0:
            prob_y = torch.matmul(y.unsqueeze(1), Qtb.y).squeeze(1).clamp_min(1e-9)
            prob_y = prob_y / prob_y.sum(dim=-1, keepdim=True).clamp_min(1e-9)
            y_idx = prob_y.multinomial(1).squeeze(-1)
            y_t = F.one_hot(y_idx, num_classes=self.ydim_output).type_as(X)
        else:
            y_t = torch.empty((X.size(0), 0), dtype=X.dtype, device=X.device)

        z_t = utils.PlaceHolder(X=X_t, E=E_t, y=y_t).mask(node_mask)

        noisy_data = {
            't_int': t_int,
            't': t_float,
            'beta_t': beta_t,
            'alpha_s_bar': alpha_s_bar,
            'alpha_t_bar': alpha_t_bar,
            'X_t': z_t.X,
            'E_t': z_t.E,
            'y_t': z_t.y,
            'node_mask': node_mask
        }
        return noisy_data

    def forward(self, noisy_data, extra_data, node_mask, return_intermediate_outputs=False):
        X = torch.cat((noisy_data['X_t'], extra_data.X), dim=2).float()
        E = torch.cat((noisy_data['E_t'], extra_data.E), dim=3).float()
        y = torch.hstack((noisy_data['y_t'], extra_data.y)).float()
        if return_intermediate_outputs:
            layers: set[int] = set()
            if self.align_y and self.align_y_weight > 0:
                layers.update([self.align_y_prod_layer, self.align_y_react_layer])
            if self.enable_node_alignment:
                layers.add(self.node_alignment_layer)
            intermediate_layers = tuple(sorted(layers)) if layers else (2, 3, 4)
            include_E = self.enable_node_alignment and self.node_alignment_projector_type == "edgegin"
            return self.model(
                X,
                E,
                y,
                node_mask,
                return_intermediate_outputs=True,
                intermediate_output_layers=intermediate_layers,
                include_intermediate_E=include_E,
            )
        return self.model(X, E, y, node_mask)

    @torch.no_grad()
    def sample_batch(
            self,
            data,
            batch_id,
            batch_size,
            keep_chain,
            number_chain_steps_to_save,
            save_final,
            sample_idx,
            save_true_reactants=True,
            use_one_hot=False,
            return_node_repr: bool = False,
    ):
        """Run sampling for a batch and return intermediate trajectories."""

        if return_node_repr:
            chain_X, chain_E, true_molecule_list, products_list, molecule_list, _, nll, ell, trajectories, node_reprs = self.sample_chain(
                data=data,
                batch_size=batch_size,
                keep_chain=keep_chain,
                number_chain_steps_to_save=number_chain_steps_to_save,
                save_true_reactants=save_true_reactants,
                use_one_hot=use_one_hot,
                return_node_repr=return_node_repr,
            )
        else:
            chain_X, chain_E, true_molecule_list, products_list, molecule_list, _, nll, ell, trajectories = self.sample_chain(
                data=data,
                batch_size=batch_size,
                keep_chain=keep_chain,
                number_chain_steps_to_save=number_chain_steps_to_save,
                save_true_reactants=save_true_reactants,
                use_one_hot=use_one_hot,
                return_node_repr=return_node_repr,
            )

        if self.visualization_tools is not None:
            self.visualize(
                chain_X=chain_X,
                chain_E=chain_E,
                true_molecule_list=true_molecule_list,
                products_list=products_list,
                molecule_list=molecule_list,
                sample_idx=sample_idx,
                batch_id=batch_id,
                save_final=save_final
            )

        if return_node_repr:
            return (
                molecule_list,
                true_molecule_list,
                products_list,
                [0] * len(molecule_list),
                nll,
                ell,
                trajectories,
                node_reprs,
            )

        return (
            molecule_list,
            true_molecule_list,
            products_list,
            [0] * len(molecule_list),
            nll,
            ell,
            trajectories,
        )

    def sample_chain_no_true_no_save(self, data, batch_size, use_one_hot=False):
        # Context product
        product, node_mask = utils.to_dense(
            data.p_x, data.p_edge_index, data.p_edge_attr, data.batch)
        product = product.mask(node_mask)
        if self.ydim_output > 0:
            if self.use_continuous_y:
                init_y = self._init_random_normal_embeddings(
                    batch_size=node_mask.shape[0],
                    dtype=product.X.dtype,
                    device=self.device,
                )
            else:
                init_y = self._init_random_one_hot(
                    batch_size=node_mask.shape[0],
                    dtype=product.X.dtype,
                    device=self.device,
                )
            product.y = init_y
        else:
            init_y = torch.empty((node_mask.shape[0], 0), device=self.device)

        # Creating context
        context = product.clone() if self.use_context else None

        # Masks for fixed and modifiable nodes
        fixed_nodes = (product.X[..., -1] == 0).unsqueeze(-1)
        modifiable_nodes = (product.X[..., -1] == 1).unsqueeze(-1)
        assert torch.all(fixed_nodes | modifiable_nodes)

        # z_T - starting state (product)
        X, E, y = product.X, product.E, init_y

        assert (E == torch.transpose(E, 1, 2)).all()

        # Iteratively sample p(z_s | z_t) for t = 1, ..., T, with s = t - 1.
        for s_int in tqdm(reversed(range(0, self.T)), total=self.T):
            t_int = s_int + 1
            s_array = s_int * torch.ones((batch_size, 1)).type_as(y)
            t_array = t_int * torch.ones((batch_size, 1)).type_as(y)
            s_norm = s_array / self.T
            t_norm = t_array / self.T
            alpha_t_bar = self.noise_schedule.get_alpha_bar(t_normalized=t_norm)
            alpha_s_bar = self.noise_schedule.get_alpha_bar(t_normalized=s_norm)

            # Sample z_s
            noisy_data = {'X_t': X, 'E_t': E, 'y_t': y,
                          't': (1 - t_norm), 'node_mask': node_mask}
            extra_data = self.compute_extra_data(noisy_data, context=context)
            pred = self.forward(noisy_data, extra_data, node_mask)
            sampled_s, discrete_sampled_s, node_log_likelihood, edge_log_likelihood = self.sample_p_zs_given_zt(
                s=s_norm,
                t=t_norm,
                X_t=X,
                E_t=E,
                y_t=y,
                X_T=product.X,
                E_T=product.E,
                y_T=product.y,
                node_mask=node_mask,
                context=context,
                use_one_hot=use_one_hot,
                precomputed_pred=pred,
            )

            if self.use_continuous_y and self.ydim_output > 0:
                y = self._ddim_step_y(y, pred.y, alpha_t_bar, alpha_s_bar)
                sampled_s.y = y.clone()
                discrete_sampled_s.y = y.clone()

            # Masking unchanged part
            if self.fix_product_nodes:
                sampled_s.X = sampled_s.X * modifiable_nodes + product.X * fixed_nodes
                sampled_s = sampled_s.mask(node_mask)

            X, E, y = sampled_s.X, sampled_s.E, sampled_s.y

        sampled_s = sampled_s.mask(node_mask, collapse=True)
        X, E, y = sampled_s.X, sampled_s.E, sampled_s.y
        molecule_list = utils.create_pred_reactant_molecules(
            X, E, data.batch, batch_size)

        return molecule_list

    def sample_chain(
            self, data, batch_size, keep_chain, number_chain_steps_to_save, save_true_reactants, use_one_hot=False, return_node_repr: bool = False
    ):
        """Sample a batch while tracking intermediate transformer representations."""
        product, node_mask = utils.to_dense(
            data.p_x, data.p_edge_index, data.p_edge_attr, data.batch)
        product = product.mask(node_mask)
        if self.ydim_output > 0:
            if self.use_continuous_y:
                init_y = self._init_random_normal_embeddings(
                    batch_size=node_mask.shape[0],
                    dtype=product.X.dtype,
                    device=self.device,
                )
            else:
                init_y = self._init_random_one_hot(
                    batch_size=node_mask.shape[0],
                    dtype=product.X.dtype,
                    device=self.device,
                )
            product.y = init_y
        else:
            init_y = torch.empty((node_mask.shape[0], 0), device=self.device)

        context = product.clone() if self.use_context else None

        fixed_nodes = (product.X[..., -1] == 0).unsqueeze(-1)
        modifiable_nodes = (product.X[..., -1] == 1).unsqueeze(-1)
        assert torch.all(fixed_nodes | modifiable_nodes)

        X, E, y = product.X, product.E, init_y

        assert (E == torch.transpose(E, 1, 2)).all()
        assert number_chain_steps_to_save < self.T

        chain_X_size = torch.Size(
            (number_chain_steps_to_save, keep_chain, X.size(1)))
        chain_E_size = torch.Size(
            (number_chain_steps_to_save, keep_chain, E.size(1), E.size(2)))
        chain_X = torch.zeros(chain_X_size, device='cpu')
        chain_E = torch.zeros(chain_E_size, device='cpu')
        nll = torch.zeros(batch_size, device=self.device, dtype=torch.float64)
        ell = torch.zeros(batch_size, device=self.device, dtype=torch.float64)

        hidden_dim_y = self.hparams.hidden_dims['dy']
        trajectories = torch.zeros(
            (batch_size, self.T, 2, hidden_dim_y), device=self.device)

        node_repr_final = None

        for s_int in tqdm(reversed(range(0, self.T)), total=self.T, leave=False, desc='Sampling step'):
            t_int = s_int + 1
            s_array = s_int * torch.ones((batch_size, 1)).type_as(y)
            t_array = t_int * torch.ones((batch_size, 1)).type_as(y)
            s_norm = s_array / self.T
            t_norm = t_array / self.T
            alpha_t_bar = self.noise_schedule.get_alpha_bar(t_normalized=t_norm)
            alpha_s_bar = self.noise_schedule.get_alpha_bar(t_normalized=s_norm)

            noisy_data = {'X_t': X, 'E_t': E, 'y_t': y,
                          't': (1 - t_norm), 'node_mask': node_mask}
            extra_data = self.compute_extra_data(noisy_data, context=context)
            pred, intermediate_outputs = self.forward(
                noisy_data, extra_data, node_mask, return_intermediate_outputs=True
            )

            time_idx = t_int - 1
            trajectories[:, time_idx, 0, :] = intermediate_outputs.get(
                'layer_2_y', torch.zeros_like(trajectories[:, 0, 0, :]))
            trajectories[:, time_idx, 1, :] = intermediate_outputs.get(
                'layer_4_y', torch.zeros_like(trajectories[:, 0, 1, :]))

            if return_node_repr:
                layer_key = f'layer_{self.node_alignment_layer}_X'
                if layer_key in intermediate_outputs:
                    # Mask padding/dummy nodes before saving; keep shape (bs, n, dx)
                    node_repr_final = intermediate_outputs[layer_key] * node_mask.unsqueeze(-1)

            sampled_s, discrete_sampled_s, node_log_likelihood, edge_log_likelihood = self.sample_p_zs_given_zt(
                s=s_norm,
                t=t_norm,
                X_t=X,
                E_t=E,
                y_t=y,
                X_T=product.X,
                E_T=product.E,
                y_T=product.y,
                node_mask=node_mask,
                context=context,
                use_one_hot=use_one_hot,
                precomputed_pred=pred
            )

            if self.use_continuous_y and self.ydim_output > 0:
                y = self._ddim_step_y(y, pred.y, alpha_t_bar, alpha_s_bar)
                sampled_s.y = y.clone()
                discrete_sampled_s.y = y.clone()

            if self.fix_product_nodes:
                sampled_s.X = sampled_s.X * modifiable_nodes + product.X * fixed_nodes
                sampled_s = sampled_s.mask(node_mask)
                discrete_sampled_s = sampled_s.clone().mask(node_mask, collapse=True)

            X, E, y = sampled_s.X, sampled_s.E, sampled_s.y

            if keep_chain > 0:
                write_index = (s_int * number_chain_steps_to_save) // self.T
                if write_index < number_chain_steps_to_save:
                    chain_X[write_index] = discrete_sampled_s.X[:keep_chain].cpu()
                    chain_E[write_index] = discrete_sampled_s.E[:keep_chain].cpu()

            nll += node_log_likelihood
            ell += edge_log_likelihood

        pred = sampled_s.clone()

        sampled_s = sampled_s.mask(node_mask, collapse=True)
        X, E, y = sampled_s.X, sampled_s.E, sampled_s.y

        if keep_chain > 0:
            final_X_chain = X[:keep_chain]
            final_E_chain = E[:keep_chain]

            chain_X[0] = final_X_chain.cpu()
            chain_E[0] = final_E_chain.cpu()

            chain_X = diffusion_utils.reverse_tensor(chain_X)
            chain_E = diffusion_utils.reverse_tensor(chain_E)

            chain_X = torch.cat(
                [chain_X, chain_X[-1:].repeat(10, 1, 1)], dim=0)
            chain_E = torch.cat(
                [chain_E, chain_E[-1:].repeat(10, 1, 1, 1)], dim=0)
            assert chain_X.shape[0] == (number_chain_steps_to_save + 10)

        true_molecule_list = utils.create_true_reactant_molecules(
            data, batch_size) if save_true_reactants else []
        products_list = utils.create_input_product_molecules(data, batch_size)
        molecule_list = utils.create_pred_reactant_molecules(
            X, E, data.batch, batch_size)

        if return_node_repr:
            if node_repr_final is None:
                node_repr_final = torch.zeros((batch_size, X.shape[1], self.hparams.hidden_dims['dx']), device=self.device)
            node_repr_final = node_repr_final.detach().cpu()
            return (
                chain_X, chain_E, true_molecule_list, products_list, molecule_list, pred,
                nll.detach().cpu().numpy().tolist(),
                ell.detach().cpu().numpy().tolist(),
                trajectories.detach(),
                node_repr_final,
            )

        return (
            chain_X, chain_E, true_molecule_list, products_list, molecule_list, pred,
            nll.detach().cpu().numpy().tolist(),
            ell.detach().cpu().numpy().tolist(),
            trajectories.detach(),
        )

    def visualize(
            self,
            chain_X,
            chain_E,
            true_molecule_list,
            products_list,
            molecule_list,
            sample_idx,
            batch_id,
            save_final
    ):
        current_samples_path = os.path.join(
            self.graphs_dir, f'epoch{self.current_epoch}_b{batch_id}')
        current_chains_dir = os.path.join(
            self.chains_dir, f'epoch_{self.current_epoch}')

        if sample_idx == 0:
            # 1. Visualize chains
            num_molecules = chain_X.shape[1]
            for i in range(num_molecules):
                results_path = os.path.join(
                    current_chains_dir, f'molecule_{batch_id + i}')
                os.makedirs(results_path, exist_ok=True)
                self.visualization_tools.visualize_chain(
                    path=results_path,
                    nodes_list=chain_X[:, i, :].numpy(),
                    adjacency_matrix=chain_E[:, i, :].numpy(),
                )

            # 2. Visualize true reactants
            self.visualization_tools.visualize(
                path=current_samples_path,
                molecules=true_molecule_list,
                num_molecules_to_visualize=save_final,
                prefix='true_',
            )

            # 3. Visualize input products
            self.visualization_tools.visualize(
                path=current_samples_path,
                molecules=products_list,
                num_molecules_to_visualize=save_final,
                prefix='input_product_',
            )

        # Visualize predicted reactants
        self.visualization_tools.visualize(
            path=current_samples_path,
            molecules=molecule_list,
            num_molecules_to_visualize=save_final,
            prefix=f'pred_',
            suffix=f'_{sample_idx}'
        )

    def sample_p_zs_given_zt(self, s, t, X_t, E_t, y_t, X_T, E_T, y_T, node_mask, context=None, use_one_hot=False, precomputed_pred=None):
        """Sample from p(z_s | z_t) optionally reusing pre-computed network outputs."""
        bs, n = X_t.shape[:2]
        t = 1 - t
        beta_t = self.noise_schedule(t_normalized=t)  # (bs, 1)

        if precomputed_pred is None:
            noisy_data = {'X_t': X_t, 'E_t': E_t,
                          'y_t': y_t, 't': t, 'node_mask': node_mask}
            extra_data = self.compute_extra_data(noisy_data, context=context)
            pred = self.forward(noisy_data, extra_data, node_mask)
        else:
            pred = precomputed_pred

        pred_X = F.softmax(pred.X, dim=-1)  # bs, n, d0
        pred_E = F.softmax(pred.E, dim=-1)  # bs, n, n, d0
        pred_y = None
        if (not self.use_continuous_y) and self.ydim_output > 0:
            pred_y = F.softmax(pred.y, dim=-1)

        if use_one_hot:
            x_mask = node_mask.unsqueeze(-1).float()
            e_mask1 = x_mask.unsqueeze(2).float()
            e_mask2 = x_mask.unsqueeze(1).float()
            pred_X = F.one_hot(pred.X.argmax(dim=-1),
                               num_classes=self.Xdim_output).float() * x_mask
            pred_E = F.one_hot(pred.E.argmax(
                dim=-1), num_classes=self.Edim_output).float() * e_mask1 * e_mask2
            if pred_y is not None:
                pred_y = F.one_hot(pred.y.argmax(dim=-1), num_classes=self.ydim_output).float()

        if (not self.use_continuous_y) and self.ydim_output > 0 and pred_y is not None and pred_y.numel() > 0:
            target_y = pred_y
        else:
            target_y = y_T

        Qt = self.transition_model.get_Qt(
            beta_t=beta_t,
            X_T=pred_X,
            E_T=pred_E,
            y_T=target_y,
            node_mask=node_mask,
            device=self.device,
        )

        unnormalized_prob_X = X_t.unsqueeze(-2) @ Qt.X
        unnormalized_prob_X = unnormalized_prob_X.squeeze(-2)
        unnormalized_prob_X[torch.sum(unnormalized_prob_X, dim=-1) == 0] = 1e-5
        prob_X = unnormalized_prob_X / \
            torch.sum(unnormalized_prob_X, dim=-1, keepdim=True)

        E_T_flat = E_t.flatten(start_dim=1, end_dim=2)
        Qt_E_flat = Qt.E.flatten(start_dim=1, end_dim=2)
        unnormalized_prob_E = E_T_flat.unsqueeze(-2) @ Qt_E_flat
        unnormalized_prob_E = unnormalized_prob_E.squeeze(-2)
        unnormalized_prob_E[torch.sum(unnormalized_prob_E, dim=-1) == 0] = 1e-5
        prob_E = unnormalized_prob_E / \
            torch.sum(unnormalized_prob_E, dim=-1, keepdim=True)
        prob_E = prob_E.reshape(bs, n, n, pred_E.shape[-1])

        assert ((prob_X.sum(dim=-1) - 1).abs() < 1e-4).all()
        assert ((prob_E.sum(dim=-1) - 1).abs() < 1e-4).all()

        prob_y = None
        if (not self.use_continuous_y) and self.ydim_output > 0 and y_t.numel() > 0:
            prob_y = torch.matmul(y_t.unsqueeze(1), Qt.y).squeeze(1).clamp_min(1e-9)
            prob_y = prob_y / prob_y.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        sampled_s = diffusion_utils.sample_discrete_features(
            prob_X, prob_E, node_mask=node_mask, probY=prob_y)

        X_s = F.one_hot(sampled_s.X, num_classes=self.Xdim_output).float()
        E_s = F.one_hot(sampled_s.E, num_classes=self.Edim_output).float()
        if (not self.use_continuous_y) and self.ydim_output > 0 and sampled_s.y.numel() > 0:
            y_s = F.one_hot(sampled_s.y.long(), num_classes=self.ydim_output).float()
        else:
            y_s = y_t

        assert (E_s == torch.transpose(E_s, 1, 2)).all()
        assert (X_t.shape == X_s.shape) and (E_t.shape == E_s.shape)

        out_one_hot = utils.PlaceHolder(
            X=X_s, E=E_s, y=y_s)
        out_discrete = utils.PlaceHolder(
            X=X_s, E=E_s, y=y_s.clone())

        node_log_likelihood = torch.log(
            prob_X + 1e-9) + torch.log(pred_X + 1e-9)
        node_log_likelihood = (node_log_likelihood * X_s).sum(-1).sum(-1)

        edge_log_likelihood = torch.log(
            prob_E + 1e-9) + torch.log(pred_E + 1e-9)
        edge_log_likelihood = (edge_log_likelihood *
                               E_s).sum(-1).sum(-1).sum(-1)

        return (
            out_one_hot.mask(node_mask).type_as(y_t),
            out_discrete.mask(node_mask, collapse=True).type_as(y_t),
            node_log_likelihood,
            edge_log_likelihood,
        )

    def compute_q_zs_given_q_zt(self, z_t, z_T, node_mask, t):
        X_t = z_t.X.to(torch.float32)
        E_t = z_t.E.to(torch.float32)

        # Hack: in direct MB we consider flipped time flow
        bs, n = X_t.shape[:2]
        beta_t = self.noise_schedule(t_normalized=t)  # (bs, 1)

        # Normalize predictions
        X_T = z_T.X.to(torch.float32)  # bs, n, d0
        E_T = z_T.E.to(torch.float32)  # bs, n, n, d0
        y_T = z_T.y

        # Compute transition matrices given prediction
        Qt = self.transition_model.get_Qt(
            beta_t=beta_t,
            X_T=X_T,
            E_T=E_T,
            y_T=y_T,
            node_mask=node_mask,
            device=self.device,
        )  # (bs, n, dx_in, dx_out), (bs, n, n, de_in, de_out)

        # Node transition probabilities
        unnormalized_prob_X = X_t.unsqueeze(-2) @ Qt.X  # bs, n, 1, d_t
        unnormalized_prob_X = unnormalized_prob_X.squeeze(-2)  # bs, n, d_t
        unnormalized_prob_X[torch.sum(unnormalized_prob_X, dim=-1) == 0] = 1e-5
        prob_X = unnormalized_prob_X / \
            torch.sum(unnormalized_prob_X, dim=-1,
                      keepdim=True)  # bs, n, d_t-1

        # Edge transition probabilities
        E_T_flat = E_t.flatten(start_dim=1, end_dim=2)  # (bs, N, d_t)
        Qt_E_flat = Qt.E.flatten(start_dim=1, end_dim=2)  # (bs, N, d_t-1, d_t)
        # bs, N, 1, d_t
        unnormalized_prob_E = E_T_flat.unsqueeze(-2) @ Qt_E_flat
        unnormalized_prob_E = unnormalized_prob_E.squeeze(-2)  # bs, N, d_t
        unnormalized_prob_E[torch.sum(unnormalized_prob_E, dim=-1) == 0] = 1e-5
        prob_E = unnormalized_prob_E / \
            torch.sum(unnormalized_prob_E, dim=-1, keepdim=True)
        prob_E = prob_E.reshape(bs, n, n, E_T.shape[-1])

        assert ((prob_X.sum(dim=-1) - 1).abs() < 1e-4).all()
        assert ((prob_E.sum(dim=-1) - 1).abs() < 1e-4).all()

        return prob_X, prob_E

    def compute_p_zs_given_p_zt(self, z_t, pred, node_mask, t):
        p_X_T = F.softmax(pred.X, dim=-1)  # bs, n, d
        p_E_T = F.softmax(pred.E, dim=-1)  # bs, n, n, d

        prob_X = torch.zeros_like(p_X_T)  # bs, n, d
        prob_E = torch.zeros_like(p_E_T)  # bs, n, n, d

        for i in range(self.Xdim_output):
            X_T_i = F.one_hot(torch.ones_like(p_X_T[..., 0]).long(
            ) * i, num_classes=self.Xdim_output).float()
            E_T_i = F.one_hot(torch.zeros_like(
                p_E_T[..., 0]).long(), num_classes=self.Edim_output).float()
            z_T = utils.PlaceHolder(X_T_i, E_T_i)
            prob_X_i, _ = self.compute_q_zs_given_q_zt(
                z_t, z_T, node_mask, t)  # bs, n, d
            prob_X += prob_X_i * p_X_T[..., i].unsqueeze(-1)  # bs, n, d

        for i in range(self.Edim_output):
            X_T_i = F.one_hot(torch.zeros_like(
                p_X_T[..., 0]).long(), num_classes=self.Xdim_output).float()
            E_T_i = F.one_hot(torch.ones_like(p_E_T[..., 0]).long(
            ) * i, num_classes=self.Edim_output).float()
            z_T = utils.PlaceHolder(X_T_i, E_T_i)
            _, prob_E_i = self.compute_q_zs_given_q_zt(
                z_t, z_T, node_mask, t)  # bs, n, n, d
            prob_E += prob_E_i * p_E_T[..., i].unsqueeze(-1)  # bs, n, n, d

        assert ((prob_X.sum(dim=-1) - 1).abs() < 1e-4).all()
        assert ((prob_E.sum(dim=-1) - 1).abs() < 1e-4).all()

        return prob_X, prob_E

    def compute_extra_data(self, noisy_data, context=None, condition_on_t=True):
        """ At every training step (after adding noise) and step in sampling, compute extra information and append to
            the network input. """

        extra_features = self.extra_features(noisy_data)
        extra_molecular_features = self.domain_features(noisy_data)

        extra_X = torch.cat(
            (extra_features.X, extra_molecular_features.X), dim=-1)
        extra_E = torch.cat(
            (extra_features.E, extra_molecular_features.E), dim=-1)
        extra_y = torch.cat(
            (extra_features.y, extra_molecular_features.y), dim=-1)

        if context is not None:
            extra_X = torch.cat((extra_X, context.X), dim=-1)
            extra_E = torch.cat((extra_E, context.E), dim=-1)

        if condition_on_t:
            t = noisy_data['t']
            extra_y = torch.cat((extra_y, t), dim=1)
        return utils.PlaceHolder(X=extra_X, E=extra_E, y=extra_y)
