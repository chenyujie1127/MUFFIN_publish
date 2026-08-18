import argparse
import os
import multiprocessing as mp

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransE(nn.Module):
    def __init__(self, n_entities, n_relations, dim, margin=12.0):
        super(TransE, self).__init__()
        self.margin = margin
        self.entity = nn.Embedding(n_entities, dim)
        self.relation = nn.Embedding(n_relations, dim)
        nn.init.xavier_uniform_(self.entity.weight)
        nn.init.xavier_uniform_(self.relation.weight)

    def score(self, head, relation, tail):
        diff = self.entity(head) + self.relation(relation) - self.entity(tail)
        return torch.norm(diff, p=1, dim=-1)

    def calc_loss(self, heads, tails, relations, n_neg):
        pos = self.score(heads, relations, tails)
        neg_heads = torch.randint(0, self.entity.num_embeddings, (n_neg,))
        neg_tails = torch.randint(0, self.entity.num_embeddings, (n_neg,))
        neg = torch.cat([self.score(neg_heads, relations, tails),
                         self.score(heads, relations, neg_tails)])
        loss = F.relu(self.margin + pos - neg).mean()
        return loss


def load_triples(path):
    triples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            h, r, t = line.split('\t')
            triples.append((int(h), int(r), int(t)))
    return triples


def eval_sampler(args, model, sampler_heads, sampler_tails, name):
    """Negative-ranking MRR over a shard of (head, tail) pairs."""
    model.eval()
    device = args.device
    mrr = 0.0
    n = 0
    with torch.no_grad():
        for head, tail in zip(sampler_heads, sampler_tails):
            head_t = torch.as_tensor([head], dtype=torch.long, device=device).view(1, 1)
            tail_t = torch.as_tensor([tail], dtype=torch.long, device=device).view(1, 1)
            rel_t = torch.zeros(1, 1, dtype=torch.long, device=device)
            true_score = model.score(head_t, rel_t, tail_t).item()
            candidates = torch.arange(model.entity.num_embeddings, device=device).unsqueeze(0)
            head_exp = head_t.expand(-1, model.entity.num_embeddings)
            rel_exp = rel_t.expand(-1, model.entity.num_embeddings)
            cand_scores = model.score(head_exp, rel_exp, candidates)
            rank = int((cand_scores <= true_score).sum().item()) + 1
            mrr += 1.0 / rank
            n += 1
    mrr = mrr / max(n, 1)
    print('{} MRR: {:.4f}'.format(name, mrr))
    return mrr


def _shard(data, i, num_proc):
    heads = [t[0] for t in data[i::num_proc]]
    tails = [t[2] for t in data[i::num_proc]]
    return heads, tails


def valid_mp(args, model, samplers, i, name, queue):
    heads, tails = samplers
    metric = eval_sampler(args, model, heads, tails, name)
    queue.put(metric)


def test_mp(args, model, samplers, i, name, queue):
    heads, tails = samplers
    metric = eval_sampler(args, model, heads, tails, name)
    queue.put(metric)


def test(args, queue):
    metrics = [queue.get() for _ in range(args.num_proc)]
    return sum(metrics) / len(metrics)


def parse_args():
    parser = argparse.ArgumentParser(description='KG embedding pretraining (TransE).')
    parser.add_argument('--model_name', nargs='?', default='TransE_l2', help='Model name.')
    parser.add_argument('--dataset', nargs='?', default='DRKG', help='Dataset name.')
    parser.add_argument('--data_path', nargs='?', default='data/DRKG/', help='Data path.')
    parser.add_argument('--data_files', nargs='+', default=['train.tsv'], help='Triple files.')
    parser.add_argument('--hidden_dim', type=int, default=100, help='Embedding dimension.')
    parser.add_argument('--gamma', type=float, default=12.0, help='Margin (gamma).')
    parser.add_argument('--num_proc', type=int, default=2, help='Number of evaluation processes.')
    parser.add_argument('--neg_sample_size_eval', type=int, default=1000, help='Negative samples for evaluation.')
    parser.add_argument('--gpu', type=int, nargs='+', default=[0], help='GPU ids.')
    args = parser.parse_args()
    args.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    return args


if __name__ == '__main__':
    args = parse_args()

    # Derive the vocabulary and (re)build the model from the training triples.
    triples = []
    for name in args.data_files:
        path = os.path.join(args.data_path, name)
        if os.path.exists(path):
            triples.extend(load_triples(path))
    if triples:
        n_entities = max([max(h, t) for h, _, t in triples] + [0]) + 1
        n_relations = max([r for _, r, _ in triples] + [0]) + 1
    else:
        n_entities, n_relations = 10, 1
    model = TransE(n_entities, n_relations, args.hidden_dim, args.gamma).to(args.device)

    valid_data = triples
    test_data = triples

    # ===================== evaluation =====================
    queue = mp.Queue()

    # per-process shards for the validation / test samplers
    valid_shards = [_shard(valid_data, i, args.num_proc) for i in range(args.num_proc)]
    valid_sampler_heads = [s[0] for s in valid_shards]
    valid_sampler_tails = [s[1] for s in valid_shards]
    test_shards = [_shard(test_data, i, args.num_proc) for i in range(args.num_proc)]
    test_sampler_heads = [s[0] for s in test_shards]
    test_sampler_tails = [s[1] for s in test_shards]

    # spawn + join validation processes
    valid_procs = []
    for i in range(args.num_proc):
        proc = mp.Process(target=valid_mp, args=(args,
                                                 model,
                                                 [valid_sampler_heads[i], valid_sampler_tails[i]],
                                                 i,
                                                 'Valid',
                                                 queue))
        valid_procs.append(proc)
        proc.start()
    for p in valid_procs:
        p.join()
    valid_mrr = [queue.get() for _ in range(args.num_proc)]
    print('Valid MRR: {:.4f}'.format(sum(valid_mrr) / max(len(valid_mrr), 1)))

    # spawn + join test processes
    test_procs = []
    for i in range(args.num_proc):
        proc = mp.Process(target=test_mp, args=(args,
                                                model,
                                                [test_sampler_heads[i], test_sampler_tails[i]],
                                                i,
                                                'Test',
                                                queue))
        test_procs.append(proc)
        proc.start()
    for p in test_procs:
        p.join()
    test_mrr = test(args, queue)
    print('Test MRR: {:.4f}'.format(test_mrr))
