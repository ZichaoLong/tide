"""Region-window evaluators for the current strictly layered FC/HB instances."""
from dataclasses import dataclass, fields, is_dataclass
import torch
from torch import nn

from .config import ModelConfig
from .residual import PrivateScore, Independent, Carriers, UniformScore
from .topology import build_topology
from .reception import Reception
from .region import Description, RegionNetwork, all_real_inputs_constant_zero, region_control
from .pool_support import PoolSupportCounts, observe_pool_support
from .kv import KVMemory
from .parameters import NodeOwners


def reception_groups(degrees):
    """Minimum padded size among two contiguous degree ranges, in original row order.

    One cut bounds launch overhead. A small or fairly uniform region keeps its
    ordinary path. Only topology enters the plan, never the current mass/support.
    """
    width = max(degrees, default=0)
    slots = len(degrees) * width
    if slots < 512:
        return ()
    counts = {}
    for d in degrees:
        counts[d] = counts.get(d, 0) + 1
    n = 0
    best, cut = slots, None
    for d in sorted(counts):
        n += counts[d]
        cost = n * max(1, d) + (len(degrees) - n) * width
        if cost < best:
            best, cut = cost, d
    if best * 2 > slots:
        return ()
    return tuple(tuple(i for i, d in enumerate(degrees) if (d <= cut) == low) for low in (True, False))


def _number(keys):
    lookup = {}
    return [lookup.setdefault(key,len(lookup)) for key in keys]


def detach_state(value):
    if isinstance(value,torch.Tensor):
        return value.detach()
    if is_dataclass(value):
        return type(value)(**{f.name:detach_state(getattr(value,f.name)) for f in fields(value)})
    if isinstance(value,dict):
        return {k:detach_state(v) for k,v in value.items()}
    if isinstance(value,tuple) and hasattr(value,"_fields"):
        return type(value)(*(detach_state(v) for v in value))
    if isinstance(value,(tuple,list)):
        return type(value)(detach_state(v) for v in value)
    return value


@dataclass
class LayerOutput:
    values: torch.Tensor
    strengths: torch.Tensor
    constant_zero = None  # Legacy and independently supplied banks carry no face proof.

    # Clock and all-inbound proofs belong to the attached computation. They
    # travel with live banks, without adding fields to private checkpoints.
    _derived_zero = None

    @staticmethod
    def from_region(values, strengths, constant_zero, derived_zero=None):
        bank = (LayerOutput(values, strengths) if constant_zero is None else
                AllocatedLayerOutput(values, strengths, constant_zero))
        if derived_zero is not None:
            bank._derived_zero = derived_zero
        return bank

    def __getstate__(self):
        state = vars(self).copy()
        state.pop("_derived_zero", None)
        return state

    def _faces(self):
        # A caller can re-root a pending strength as an independent input.
        if self.strengths.requires_grad and self.strengths.is_leaf:
            return None, None
        return self.constant_zero, self._derived_zero

    def routing_face(self):
        face, derived = self._faces()
        if face is None or derived is None:
            return derived if face is None else face
        return face | derived

    def as_pending(self):
        if self.strengths.requires_grad:
            return LayerOutput.from_region(self.values, self.strengths, *self._faces())
        return LayerOutput.from_region(self.values, self.strengths, self.strengths == 0)

    def map_tensors(self, transform):
        face, derived = self._faces()
        return LayerOutput.from_region(transform(self.values), transform(self.strengths),
                                       None if face is None else transform(face),
                                       None if derived is None else transform(derived))

    def select(self, index):
        return self.map_tensors(lambda tensor: tensor[index])

    def index_select(self, ids):
        return self.map_tensors(lambda tensor: tensor.index_select(0, ids))

    def tail(self):
        return self.map_tensors(lambda tensor: tensor[:, :, -1:].clone())

    @staticmethod
    def cat(banks):
        strengths = [bank.strengths for bank in banks]
        faces, derived = zip(*(bank._faces() for bank in banks))
        return LayerOutput.from_region(torch.cat([bank.values for bank in banks]), torch.cat(strengths),
                                      cat_constant_zero(faces, strengths), cat_constant_zero(derived, strengths))


@dataclass
class AllocatedLayerOutput(LayerOutput):
    # A separate type leaves the fields and state digest of old checkpoints intact.
    constant_zero: torch.Tensor


def cat_constant_zero(faces, strengths, dim=0):
    if all(face is None for face in faces):
        return None
    return torch.cat([torch.zeros_like(s, dtype=torch.bool) if face is None else face
                      for face, s in zip(faces, strengths)], dim)


@dataclass
class ModelState:
    position: int
    memories: tuple
    pending: tuple


@dataclass
class WeakLogState(ModelState):
    """Pending strengths and KV weights use weak-log-v1 coordinates."""


@dataclass
class Result:
    values: torch.Tensor  # [output node, B, position/logical tick, d]
    strengths: torch.Tensor
    times: torch.Tensor
    state: ModelState
    work: dict | None = None

    def readout(self):
        total = self.strengths.sum(0)
        denominator = torch.where(total>1,total,torch.ones_like(total))
        return (self.values*self.strengths[...,None]).sum(0)/denominator[...,None]


@dataclass
class WeakLogResult(Result):
    strength_coordinates: torch.Tensor | None = None

    def readout(self):
        from .weak_mass import above_one, decode, weak, wide
        code = self.strength_coordinates
        if not bool(weak(code).any()):
            return super().readout()
        mass = decode(wide(code))
        total = mass.sum(0)
        denominator = torch.where(above_one(mass.movedim(0, -1)), total, 1.)
        return ((wide(self.values)*mass[..., None]).sum(0)/denominator[..., None]).to(self.values)


class TideModel(nn.Module):
    def __init__(self,config:ModelConfig):
        super().__init__()
        self.config = config
        self.weak_log = config.shannon_support_policy == "weak-log-v1"
        self._pool_counts = PoolSupportCounts() if config.pool_support_policy != "strict" else None
        self.graph = graph = build_topology(config.topology)
        n,d = len(graph.nodes),config.d
        self.settle = graph.config.timing == "settle"
        self.clock = config.clock.resolve(graph.period, self.settle)
        self.fixed_regions = tuple(all(graph.nodes[v].role=="H" for v in nodes) and
                                   (graph.config.partition=="singleton" or config.hub_allocation=="fixed_pass")
                                   for nodes in graph.regions)
        ordinary_kind, hub_kind = {"K": ("K", "K"), "S": ("S", "S"),
                                   "X": ("K", "S"), "X_reverse": ("S", "K")}[config.memory]
        self.kinds = [hub_kind if node.role=="H" else ordinary_kind for node in graph.nodes]
        if config.kv_width is not None and "K" not in self.kinds:
            raise ValueError("kv_width is unused by a graph without K-memory nodes")
        gkeys = [(node.layer,node.role,self.kinds[node.id]) for node in graph.nodes]
        if config.sharing=="region_shared":
            gkeys = [(node.region,key) for node,key in zip(graph.nodes,gkeys)]
        groups = None if config.sharing=="independent" else _number(gkeys)
        memory_sharing = config.memory_sharing or config.sharing
        memory_keys = [(node.layer,node.role,self.kinds[node.id]) for node in graph.nodes]
        if memory_sharing=="region_shared":
            memory_keys = [(node.region,key) for node,key in zip(graph.nodes,memory_keys)]
        sources = [set(graph.edges[e].source_class for e in graph.incoming[v.id]) |
                   ({"ext"} if v.layer==0 else set()) for v in graph.nodes]
        local_backend = config.local_attention_backend or config.attention_backend
        self.receive = Reception(sources,d,config.aggregation,groups,config.adapter_rank,local_backend,
                                 qkv_backend=config.reception_qkv_backend)
        scored = [v.id for v in graph.nodes if not self.fixed_regions[v.region]]
        self.description_ids = {v:i for i,v in enumerate(scored)}
        if config.scoring == "private":
            self.describe = PrivateScore(len(scored),d)
        elif config.scoring == "uniform":
            self.describe = UniformScore()
        else:
            ids = None if groups is None else _number([gkeys[v] for v in scored])
            self.describe = Description(len(scored),d,ids,config.adapter_rank)
        self.memories = nn.ModuleDict()
        self.memory_ids = {}
        for kind in ("K","S"):
            members = [v.id for v in graph.nodes if self.kinds[v.id]==kind]
            if not members:
                continue
            self.memory_ids[kind] = {v:i for i,v in enumerate(members)}
            ffn_groups = None if groups is None else _number([gkeys[v] for v in members])
            memory_groups = None if memory_sharing=="independent" else _number([memory_keys[v] for v in members])
            args = (len(members),d,memory_groups,config.adapter_rank,graph.period)
            kwargs = dict(settle=self.settle,backend=config.attention_backend,chunk=config.attention_chunk,
                          ffn_width=config.ffn_width,ffn_groups=ffn_groups,
                          ffn_packing=config.ffn_packing,ffn_weight_access=config.ffn_weight_access)
            if kind=="K":
                kvkeys = [(graph.nodes[v].layer,graph.nodes[v].region) if memory_sharing=="region_shared"
                          else (graph.nodes[v].layer,tuple(sorted(set(graph.nodes[u].role for u in graph.regions[graph.nodes[v].region]))))
                          for v in members]
                kv_groups = None if memory_sharing=="independent" else _number(kvkeys)
                self.memories[kind] = KVMemory(*args,**kwargs,kv_groups=kv_groups,
                                              position_period=self.clock.position_period,
                                              window=self.clock.kv_window,short_decay=self.clock.short_decay,
                                              kv_width=config.kv_width)
                self.memories[kind].unit_weights = graph.config.kind=="fc"
            else:
                from .ssd_memory import SSDMemory
                self.memories[kind] = SSDMemory(*args,**kwargs,short_decay=self.clock.short_decay,
                                               conv_stride=self.clock.ssd_stride,
                                               summary_backend=config.ssd_summary_backend,
                                               scan_backend=config.ssd_scan_backend)
        rkeys = [(graph.region_ranks[r],tuple(sorted(set(graph.nodes[v].role for v in nodes))))
                 for r,nodes in enumerate(graph.regions)]
        fixed = self.fixed_regions
        region_keys = [rkeys[r] if config.sharing=="layer_shared" else r for r in range(len(graph.regions)) if not fixed[r]]
        labels = _number(region_keys)
        iterator = iter(labels)
        self.region_group = [-1 if skip else next(iterator) for skip in fixed]
        self.regional = nn.ModuleList(RegionNetwork(d,local_backend) if config.scoring == "regional" else Independent() for _ in set(labels))
        self.receive.weak_log = self.weak_log
        for module in (*self.regional, *self.memories.values()):
            module.weak_log = self.weak_log
        self.inputs = nn.ModuleDict({role:nn.Linear(config.input_dim or d,d,bias=False)
                                    for role in sorted(set(graph.nodes[v].role for v in graph.input_nodes))})
        self.layer_nodes = [tuple(v.id for v in graph.nodes if v.layer==l) for l in range(len(graph.widths))]
        self.layer_regions = [tuple(r for r,vs in enumerate(graph.regions) if graph.nodes[vs[0]].layer==l)
                              for l in range(len(graph.widths))]
        self._routes = self._make_routes()
        self._row_groups = {}
        if config.reception_layout == "degree":
            for region, nodes in enumerate(graph.regions):
                groups = reception_groups(tuple(len(graph.incoming[v]) for v in nodes))
                if groups:
                    self._row_groups[region] = groups
        self._reception_masks = {}
        self._static_owners = {}
        self._device_routes = {}
        self._static_rows = {}
        last_use = list(range(len(self.layer_nodes)))
        for region, (_, banks) in enumerate(self._routes):
            consumer = self.graph.nodes[self.graph.regions[region][0]].layer
            for origin in banks:
                last_use[origin] = max(last_use[origin], consumer)
        self._release_layers = [tuple(origin for origin, last in enumerate(last_use)
                                      if last == layer and origin != len(last_use)-1)
                                for layer in range(len(last_use))]

    def _make_routes(self):
        routes = []
        labels = self.receive.embedding.labels
        local = {v:i for nodes in self.layer_nodes for i,v in enumerate(nodes)}
        for nodes in self.graph.regions:
            width = max(1,max(len(self.graph.incoming[v]) for v in nodes))
            classes = torch.zeros((len(nodes),width),dtype=torch.long)
            banks = {}
            for row,v in enumerate(nodes):
                if self.graph.nodes[v].layer==0:
                    classes[row,0] = labels["ext"]
                for slot,eid in enumerate(self.graph.incoming[v]):
                    edge = self.graph.edges[eid]
                    layer = self.graph.nodes[edge.src].layer
                    if layer not in banks:
                        banks[layer] = (torch.zeros((len(nodes),width),dtype=torch.long),
                                        torch.zeros((len(nodes),width),dtype=torch.bool))
                    banks[layer][0][row,slot] = local[edge.src]
                    banks[layer][1][row,slot] = True
                    classes[row,slot] = labels[edge.source_class]
                if self.graph.incoming[v]:
                    classes[row,len(self.graph.incoming[v]):] = classes[row,0]
            routes.append((classes,banks))
        return routes

    def _silent_ingress_ticks(self, ticks, inject):
        if self.settle:
            return None
        if not inject:
            return torch.ones_like(ticks, dtype=torch.bool)
        return ticks.remainder(self.graph.period) != 0

    def _route_tensors(self, region, device, rows=None):
        # Only immutable metadata, never sender activations or autograd roots.
        key = (region, torch.device(device), rows)
        if key not in self._device_routes:
            classes, banks = self._routes[region]
            with torch.inference_mode(False):
                if rows is not None:
                    # Slice immutable CPU metadata, keeping the edge prefix of
                    # each node. Never gather the original padded value bank.
                    nodes = self.graph.regions[region]
                    width = max(1, max(len(self.graph.incoming[nodes[i]]) for i in rows))
                    idx = list(rows)
                    classes = classes[idx, :width]
                    banks = {l: (ids[idx, :width], valid[idx, :width])
                             for l, (ids, valid) in banks.items()}
                self._device_routes[key] = (classes.to(device), {
                    layer: (idx.to(device), mask.to(device)) for layer, (idx, mask) in banks.items()
                })
        return self._device_routes[key]

    def _static_row_index(self, values, device, dtype=torch.int64):
        key = (tuple(values), torch.device(device), dtype)
        if key not in self._static_rows:
            with torch.inference_mode(False):
                self._static_rows[key] = torch.tensor(key[0], device=device, dtype=dtype)
        return self._static_rows[key]

    def _incoming(self,region,layers,pending,embedded,b,length,device,inject=True,*,routes=None,
                  return_constant_zero=False,silent_ingress=None,rows=None):
        nodes = self.graph.regions[region]
        if rows is not None:
            nodes = tuple(nodes[i] for i in rows)
        classes,banks = self._route_tensors(region, device, rows) if routes is None else routes
        if self.graph.nodes[nodes[0]].layer==0:
            content = torch.stack([embedded[self.graph.nodes[v].role] for v in nodes])[:,:,:,None,:]
            mass = content.new_ones((len(nodes),b,length,1))
            if not inject:
                mass = torch.zeros_like(mass)
            elif not self.settle:
                if silent_ingress is None:
                    silent_ingress = self._silent_ingress_ticks(torch.arange(length,device=device), inject)
                mass = mass.masked_fill(silent_ingress[None,None,:,None], 0)
            message = content, mass, classes.to(device)
            return (*message, None) if return_constant_zero else message
        content = mass = None
        input_dtype = embedded["D"].dtype
        constant_zero = None
        for layer,(indices,mask) in banks.items():
            source = layers[layer]
            face = source.routing_face()
            if not self.settle:
                # In the current window the external clock fixes the first
                # layer's sender upper bound at zero on silent ticks. The
                # previous bank has its own provenance, including caller roots.
                if layer == 0 and silent_ingress is not None and source._derived_zero is None:
                    silent = silent_ingress.expand_as(source.strengths)
                    face = silent if face is None else face | silent
                previous = pending[layer] if pending else LayerOutput(torch.zeros_like(source.values[:,:,:1]),
                                                                      torch.zeros_like(source.strengths[:,:,:1]))
                values = torch.cat((previous.values,source.values[:,:,:-1]),2)
                strengths = torch.cat((previous.strengths,source.strengths[:,:,:-1]),2)
                prior_face = previous.routing_face() if previous.strengths.requires_grad else previous.strengths == 0
                face = cat_constant_zero((prior_face, None if face is None else face[:, :, :-1]),
                                         (previous.strengths, source.strengths[:, :, :-1]), dim=2)
            else:
                values,strengths = source.values,source.strengths
            ids,valid = indices.to(device),mask.to(device)
            part = torch.where(valid[:,None,None,:,None], values[ids].permute(0,2,3,1,4), 0)
            weight = torch.where(valid[:,None,None,:], strengths[ids].permute(0,2,3,1), 0)
            if content is None:
                # The first bank already supplies structural zeros. Preserve
                # dtype promotion from the former zero-initialized buffers.
                content = part.to(torch.promote_types(input_dtype, part.dtype))
                mass = weight.to(torch.promote_types(input_dtype, weight.dtype))
            else:
                content = content + part
                mass = mass + weight
            del part, weight
            if face is not None:
                routed = face[ids].permute(0,2,3,1) & valid[:,None,None,:]
                constant_zero = routed if constant_zero is None else constant_zero | routed
        if content is None:
            content = embedded["D"].new_zeros((len(nodes),b,length,classes.shape[1],self.config.d))
            mass = content[...,0] * 0
        if constant_zero is not None:
            # Project each routed mass before its consumers sum, normalize or
            # share its cotangent. Keep independently variable and positive roots.
            constant_zero = constant_zero & (mass == 0)
            mass = mass.masked_fill(constant_zero, 0)
        message = content, mass, classes.to(device)
        return (*message, constant_zero) if return_constant_zero else message

    def _join_rows(self, region, pieces):
        result = torch.cat(pieces)
        order = sum(self._row_groups[region], ())
        if order == tuple(range(len(order))):
            return result
        inverse = sorted(range(len(order)), key=order.__getitem__)
        return result.index_select(0, self._static_row_index(inverse, result.device))

    def _region_incoming(self, region, *args, **kwargs):
        groups = self._row_groups.get(region)
        if not groups:
            return self._incoming(region, *args, **kwargs)
        chunks = [self._incoming(region, *args, rows=rows, **kwargs) for rows in groups]
        content, mass, classes, faces = zip(*chunks)
        # Keep the existing proof interface for the sender and regional gate.
        # Only the small boolean root masks regain the original slot width.
        proof = None
        if any(f is not None for f in faces):
            width = self._routes[region][0].shape[1]
            proof = self._join_rows(region, [
                torch.nn.functional.pad(f if f is not None else torch.zeros_like(m, dtype=torch.bool),
                                        (0, width - m.shape[-1]))
                for f, m in zip(faces, mass)])
        return content, mass, classes, proof

    def _sender_output(self, region, values, strengths, allocation_face, incoming_face, silent_ingress):
        derived = None
        if self.graph.nodes[self.graph.regions[region][0]].layer == 0:
            if silent_ingress is not None:
                derived = silent_ingress.expand_as(strengths)
        elif incoming_face is not None:
            # All real inputs are constant zero => the sender upper bound is
            # identically zero. Padding is outside the set of predecessors.
            membership = self._reception_mask((region,), strengths.device)
            derived = all_real_inputs_constant_zero(incoming_face, membership)
        return LayerOutput.from_region(values, strengths, allocation_face, derived)

    def _reception_mask(self, regions, device):
        """Cache topology membership, independent of runtime sender strength.

        Region tuples identify the exact ordered owner rows. NodeOwners' static
        possible-ID superset alone is insufficient to infer their actual order.
        This metadata cache is not persistent model or continuation state.

        Structural padding never supplies a derivative root, including when a
        legacy checkpoint sets reception_mask_padding=False. A zero prior on
        a real edge still has the declared right derivative. Multiplying an
        unmasked padding VJP by zero later is unsafe: it may already be Inf.
        """
        key = (tuple(regions), torch.device(device))
        if key not in self._reception_masks:
            # This static cache outlives the current execution mode. Training
            # Attention/checkpointing must be able to save its tensors even
            # when the first use was an inference-mode warmup.
            with torch.inference_mode(False):
                masks = []
                for region in regions:
                    classes, banks = self._routes[region]
                    mask = torch.zeros_like(classes, dtype=torch.bool)
                    if self.graph.nodes[self.graph.regions[region][0]].layer == 0:
                        mask[:, 0] = True
                    for _, valid in banks.values():
                        mask |= valid
                    masks.append(mask)
                mask = torch.cat(masks)
                # An all-real layout needs no Attention mask or extra mass write.
                self._reception_masks[key] = None if bool(mask.all()) else mask.to(device)
        return self._reception_masks[key]

    def _memory_mass(self, received):
        if self.graph.config.kind == "fc":
            return torch.ones_like(received)
        lower = received if self.weak_log else received.clamp_min(0)
        return torch.where(received >= 1, torch.ones_like(received), lower)

    def _fixed_control(self, received):
        if self.weak_log:
            from .weak_mass import twice_capped
            return twice_capped(received)
        return torch.where(received >= .5, torch.ones_like(received), 2*received)

    def _description_input(self, received):
        if self.weak_log:
            from .weak_mass import physical
            return physical(received)
        return received

    def _receive(self, contents, masses, classes, owners, edge_mask=None, constant_zero=None):
        # The whole-region policy already recomputes reception. Avoid nested
        # checkpointing while keeping the independently selectable cheap stage.
        if self.config.checkpoint_reception and not self.config.checkpoint_regions and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self.receive, contents, masses, classes, owners, edge_mask, constant_zero, use_reentrant=False)
        return self.receive(contents, masses, classes, owners, edge_mask, constant_zero)

    def _owners(self, ordered_ids, device):
        """Static owner order is known here, before any dynamic Full packing."""
        ordered = tuple(ordered_ids)
        if self.config.parameter_indexing == "gather":
            return NodeOwners(self._static_row_index(ordered, device), ordered)
        key = (ordered, torch.device(device))
        if key not in self._static_owners:
            # A metadata cache must remain usable by training after an
            # inference-mode warmup; it contains IDs, never projected weights.
            with torch.inference_mode(False):
                self._static_owners[key] = NodeOwners.from_static(ordered, device=device)
        return self._static_owners[key]

    def _evaluate_region(self, region, contents, masses, classes, time, old=None, record_work=False, constant_zero=None, carrier=None):
        """Pure regional tensor work, with explicit input/state ownership.

        Keeping the call free of publication side effects permits non-reentrant
        activation recomputation while retaining the original grad/autocast mode.
        """
        members = self.graph.regions[region]
        device = time.device
        membership = self._reception_mask((region,),device)
        if isinstance(contents, tuple):
            pieces = []
            for rows, x, m, c in zip(self._row_groups[region], contents, masses, classes):
                idx = self._static_row_index(rows, device)
                mask = membership.index_select(0, idx)[:, :c.shape[1]] if membership is not None else None
                proof = (constant_zero.index_select(0, idx)[..., :c.shape[1]]
                         if constant_zero is not None else None)
                owners = self._owners(tuple(members[i] for i in rows), device)
                pieces.append(self._receive(x, m, c, owners, mask, proof))
            received, u = (self._join_rows(region, cols) for cols in zip(*pieces))
        else:
            owners = self._owners(members,device)
            received,u = self._receive(contents,masses,classes,owners,membership,constant_zero)
        b, length = received.shape[1:3]
        if carrier is not None:
            u = u + carrier
        # Unit FC ingress and the received lower budget imply every
        # node writes unit weight. Use that exact reachable-state identity.
        mass = self._memory_mass(received)
        times = time[None,None].expand(len(members),b,length)
        desc = [u.new_zeros((len(members),b,length,self.config.d//4)) for _ in range(3)]
        desc += [u.new_zeros((len(members),b,length)) for _ in range(2)]
        contexts,saved = {},{}
        for kind in self.memories:
            idx = [i for i,v in enumerate(members) if self.kinds[v]==kind]
            if not idx:
                continue
            sub = self._static_row_index(idx, device)
            possible = tuple(self.memory_ids[kind][members[i]] for i in idx)
            mids = self._owners(possible,device)
            previous = None if old is None else old[kind]
            parts,context,updated = self.memories[kind].prepare(u[sub],mass[sub],times[sub],mids,previous)
            desc = [a.index_copy(0,sub,z.to(a.dtype)) for a,z in zip(desc,parts)]
            contexts[kind] = (sub,context)
            saved[kind] = updated
        roles = self._static_row_index([self.graph.nodes[v].role=="H" for v in members], device, torch.bool)
        face = None
        if self.fixed_regions[region]:
            control = self._fixed_control(received)
        else:
            possible = tuple(self.description_ids[v] for v in members)
            description_owners = self._owners(possible,device)
            z,score = self.describe(u,self._description_input(received),desc,description_owners)
            prior_face = all_real_inputs_constant_zero(constant_zero, membership)
            score = self.regional[self.region_group[region]](z,score,mass,prior_face)
            control,face = region_control(score,received,roles,self.config.budget or max(1,self.graph.config.n//32),
                                          self.config.allocation,self.graph.config.partition,self.config.allocation_support_policy,
                                          return_constant_zero=True)
        full = torch.zeros_like(u)
        measured = None
        if record_work:
            positive = sum((m != 0).sum() for m in masses) if isinstance(masses, tuple) else (masses != 0).sum()
            measured = torch.stack(((received!=0).sum(),(control!=0).sum(),positive,
                                    torch.as_tensor(received.numel(),device=device)))
        for kind,(sub,context) in contexts.items():
            full = full.index_copy(0,sub,self.memories[kind].finish(context,control[sub].abs() if self.weak_log else control[sub]).to(full.dtype))
        return full, control, saved, measured, face

    def _score_regions(self, regions, z, score, mass, constant_zero=None):
        from .region_batch import regional_scores
        return regional_scores([self.regional[self.region_group[r]] for r in regions], z, score, mass, constant_zero)

    def _region_batches(self, regions, state):
        from .region_batch import state_signature
        buckets = {}
        for region in regions:
            members = self.graph.regions[region]
            key = (tuple((self.graph.nodes[v].role, self.kinds[v]) for v in members),
                   self._routes[region][0].shape[1], self.region_group[region] < 0,
                   state_signature(None if state is None else state.memories[region]))
            buckets.setdefault(key, []).append(region)
        return [tuple(group[i:i+self.config.region_batch_size]) for group in buckets.values()
                for i in range(0, len(group), self.config.region_batch_size)]

    def forward(self,x,state=None,*,record_work=False):
        if self._pool_counts is not None and self.training:
            with observe_pool_support(self._pool_counts):
                result = self._run(x,state,record_work=record_work)
            if record_work:
                result.work["pool_support_training_forwards"] = vars(self._pool_counts).copy()
            return result
        return self._run(x,state,record_work=record_work)

    def flush(self,state,*,record_work=False):
        """Finish a finite Timed input stream without inventing new messages.

        Returns enough whole input periods to drain every strictly layered path.
        Settle has already returned every output and does not need this call.
        The returned state's clock advances through these empty periods.
        """
        if self.settle or state is None or not state.pending:
            raise ValueError("flush requires a continued Timed stream")
        periods = (len(self.layer_nodes)-1+self.graph.period-1)//self.graph.period
        bank = state.pending[0]
        sample = bank.values if isinstance(bank, LayerOutput) else bank.regions[0].values
        x = sample.new_zeros((sample.shape[1],periods,self.config.input_dim or self.config.d))
        return self._run(x,state,record_work=record_work,inject=False)

    def _run(self,x,state=None,*,record_work=False,inject=True):
        if isinstance(state, WeakLogState) and not self.weak_log:
            raise ValueError("weak-log private state requires its matching mass policy")
        result = self._run_window(x, state, record_work=record_work, inject=inject)
        if not self.weak_log:
            return result
        from .weak_mass import physical
        state = result.state
        return WeakLogResult(result.values, physical(result.strengths), result.times,
                             WeakLogState(state.position, state.memories, state.pending), result.work, result.strengths)

    def _run_window(self,x,state=None,*,record_work=False,inject=True):
        if x.dtype not in (torch.float32,torch.float64):
            raise TypeError("models use FP32; FP64 is available for accuracy verification")
        if x.ndim!=3 or x.shape[-1]!=(self.config.input_dim or self.config.d) or x.shape[1]==0:
            raise ValueError("input must be nonempty [B,L,input_dim]")
        placed = hasattr(self,"_placement_spec")
        if placed and (self.config.residual != "none" or self.config.scoring != "regional"):
            raise ValueError("new bindings currently support replicated placement")
        carriers = None if self.config.residual == "none" else Carriers(self.graph,x,self.config.residual)
        if placed and self._placement_spec["kind"] == "hb-region-shards-1":
            from .region_placement import run_region_model
            return run_region_model(self, x, state, record_work=record_work, inject=inject)
        if placed:
            from .placement import move_tensors
            transport = self._placement_spec.get("transport","direct")
            x = move_tensors(x,self._placement_devices[self._layer_partitions[0]],transport)
        b,positions,_ = x.shape
        start = 0 if state is None else state.position
        if type(start) is not int or start < 0:
            raise OverflowError("state.position must be a nonnegative Python int")
        maximum = ((start+positions-1)*self.graph.period+len(self.layer_nodes) if self.settle else
                   (start+positions)*self.graph.period)
        if maximum > torch.iinfo(torch.int64).max:
            raise OverflowError("continuation logical time exceeds int64")
        length = positions if self.settle else positions*self.graph.period
        embedded = {role:projection(x) for role,projection in self.inputs.items()}
        if not self.settle:
            loc = torch.arange(positions,device=x.device)*self.graph.period
            embedded = {role:value.new_zeros((b,length,self.config.d)).index_copy(1,loc,value)
                        for role,value in embedded.items()}
        layers,newmem,pending = [],[],[]
        work = []
        for layer,regions in enumerate(self.layer_regions):
            device = self._placement_devices[self._layer_partitions[layer]] if placed else x.device
            source_layers = layers
            source_pending = () if state is None else state.pending
            if placed:
                # Copy each actual predecessor bank once per destination layer,
                # retaining its autograd edges. No unrelated earlier layer moves.
                dependencies = {origin for region in regions for origin in self._routes[region][1]}
                source_layers = list(layers)
                source_pending = list(source_pending)
                for origin in dependencies:
                    source_layers[origin] = move_tensors(layers[origin],device,transport)
                    if source_pending:
                        source_pending[origin] = move_tensors(source_pending[origin].as_pending(),device,transport)
            base = torch.arange(length,device=device,dtype=torch.int64)
            silent_ingress = self._silent_ingress_ticks(base, inject)
            time = ((base+start)*self.graph.period+layer+1 if self.settle else
                    base+start*self.graph.period+1)
            outputs,saved_regions = {},{}
            batches = self._region_batches(regions, state) if self.config.region_batch_size > 1 else [(r,) for r in regions]
            for batch_regions in batches:
                if len(batch_regions) > 1:
                    from .region_batch import evaluate_regions
                    incoming = [self._incoming(r,source_layers,source_pending,embedded,b,length,device,inject,
                                               return_constant_zero=True,silent_ingress=silent_ingress)
                                for r in batch_regions]
                    contents,masses,classes = (torch.cat([row[i] for row in incoming],0) for i in range(3))
                    old = None if state is None else [state.memories[r] for r in batch_regions]
                    if placed and old is not None:
                        old = move_tensors(old,device,transport)
                    face = cat_constant_zero([row[3] for row in incoming], [row[1] for row in incoming])
                    arguments = (self, batch_regions, contents, masses, classes, time, old, record_work, face)
                    if self.config.checkpoint_regions and torch.is_grad_enabled():
                        from torch.utils.checkpoint import checkpoint
                        fulls,ctrls,saves,measured,faces = checkpoint(evaluate_regions,*arguments,use_reentrant=False)
                    else:
                        fulls,ctrls,saves,measured,faces = evaluate_regions(*arguments)
                    outputs.update((r, self._sender_output(r, v, c, f, row[3], silent_ingress))
                                   for r, v, c, f, row in zip(batch_regions, fulls, ctrls, faces, incoming))
                    saved_regions.update(zip(batch_regions, saves))
                    if measured is not None:
                        work.append(measured)
                    continue
                region = batch_regions[0]
                contents,masses,classes,input_face = self._region_incoming(region,source_layers,source_pending,
                                                         embedded,b,length,device,inject,return_constant_zero=True,
                                                         silent_ingress=silent_ingress)
                old = None if state is None else state.memories[region]
                if placed and old is not None:
                    old = move_tensors(old,device,transport)
                arguments = (region, contents, masses, classes, time, old, record_work, input_face)
                if carriers is not None:
                    arguments += (carriers.input(layer,self.graph.regions[region]),)
                if self.config.checkpoint_regions and torch.is_grad_enabled():
                    from torch.utils.checkpoint import checkpoint
                    full, control, saved, measured, face = checkpoint(
                        self._evaluate_region, *arguments, use_reentrant=False)
                else:
                    full, control, saved, measured, face = self._evaluate_region(*arguments)
                if measured is not None:
                    work.append(measured)
                outputs[region] = self._sender_output(region, full, control, face, input_face, silent_ingress)
                saved_regions[region] = saved
            newmem.extend(saved_regions[r] for r in regions)
            layers.append(LayerOutput.cat([outputs[r] for r in regions]))
            if carriers is not None:
                carriers.advance(layer,layers[-1])
            if not self.settle:
                # A detached view would keep the entire window's storage alive.
                # Clone retains the gradient edge while owning only one tick.
                current = layers[-1]
                pending.append(current.tail())
            for origin in self._release_layers[layer]:
                layers[origin] = None
        final = layers[-1]
        if self.graph.config.terminal_hubs:
            # H-only terminal regions have no output path: preserve None gradients.
            port_values, port_controls = [], []
            for region in self.layer_regions[-1]:
                value, control = outputs[region].values, outputs[region].strengths
                ports = [i for i,v in enumerate(self.graph.regions[region]) if self.graph.nodes[v].role=="D"]
                if ports:
                    port_values.append(value if len(ports)==len(value) else value[ports])
                    port_controls.append(control if len(ports)==len(control) else control[ports])
            final = LayerOutput(torch.cat(port_values,0),torch.cat(port_controls,0))
        nextstate = ModelState(start+positions,tuple(newmem),tuple(pending))
        measured = None
        if record_work:
            measured = dict(zip(("candidates", "full", "positive_messages", "candidate_slots"),
                                torch.stack([value.to(time.device) for value in work]).sum(0).tolist()))
        if carriers is not None:
            hidden = carriers.finish(final)
            if record_work:
                measured["side_channel_elements"] = carriers.work
            return Result(hidden[None],torch.ones_like(hidden[None,...,0]),time,nextstate,measured)
        return Result(final.values,final.strengths,time,nextstate,measured)
