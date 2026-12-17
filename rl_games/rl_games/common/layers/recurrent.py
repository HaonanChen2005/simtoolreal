import torch
from torch import nn
def repackage_hidden(h):
    """Wraps hidden states in new Tensors, to detach them from their history."""

    if isinstance(h, torch.Tensor):
        return h.detach()
    else:
        return tuple(repackage_hidden(v) for v in h)

def multiply_hidden(h, mask):
    if isinstance(h, torch.Tensor):
        return h * mask
    else:
        return tuple(multiply_hidden(v, mask) for v in h)

class RnnWithDones(nn.Module):
    def __init__(self, rnn_layer):
        nn.Module.__init__(self)
        self.rnn = rnn_layer


    #got idea from ikostrikov :)
    def forward(self, input, states, done_masks=None, bptt_len=0, *, checkpoint_segments=False):
        # ignoring bptt_ln for now
        if done_masks == None:
            return self.rnn(input, states)

        max_steps = input.size()[0]
        batch_size = input.size()[1]
        out_batch = []
        not_dones = 1.0-done_masks
        has_zeros = ((not_dones.squeeze()[1:] == 0.0)
                     .any(dim=-1)
                     .nonzero()
                     .squeeze()
                     .cpu())
        # +1 to correct the masks[1:]
        if has_zeros.dim() == 0:
            # Deal with scalar
            has_zeros = [has_zeros.item() + 1]
        else:
            has_zeros = (has_zeros + 1).numpy().tolist()

        # add t=0 an`d t=T to the list
        has_zeros = [0] + has_zeros + [max_steps]
        out_batch = []

        def run_spans(sequence, hidden, cuts):
            spans = []
            for start, stop in cuts:
                hidden = multiply_hidden(hidden, not_dones[start].float().unsqueeze(0))
                output, hidden = self.rnn(sequence[start:stop], hidden)
                spans.append(output)
            return (spans[0] if len(spans) == 1 else torch.cat(spans, dim=0)), hidden

        # Preserve the original calls and resets. Recompute a few existing
        # spans at a time so backward need not retain all cuDNN workspaces.
        cuts = list(zip(has_zeros, has_zeros[1:]))
        if not checkpoint_segments:
            return run_spans(input, states, cuts)
        from torch.utils.checkpoint import checkpoint

        for i in range(0, len(cuts), 4):
            out, states = checkpoint(run_spans, input, states, cuts[i:i + 4], use_reentrant=False)
            out_batch.append(out)
        return (out_batch[0] if len(out_batch) == 1 else torch.cat(out_batch, dim=0)), states
    """
    def forward(self, input, states, done_masks=None, bptt_len = 0):
        max_steps = input.size()[0]
        batch_size = input.size()[1]
        out_batch = []

        for i in range(max_steps):
            if done_masks is not None:
                dones = done_masks[i].float().unsqueeze(0)
                states = multiply_hidden(states, 1.0-dones)
            if (bptt_len > 0) and (i % bptt_len == 0):
                states = repackage_hidden(states)
            out, states = self.rnn(input[i].unsqueeze(0), states)
            out_batch.append(out)
        return torch.cat(out_batch, dim=0), states
    """

class LSTMWithDones(RnnWithDones):
    def __init__(self, *args, **kwargs):
        lstm = torch.nn.LSTM(*args, **kwargs)
        RnnWithDones.__init__(self, lstm)

class GRUWithDones(RnnWithDones):
    def __init__(self, *args, **kwargs):
        gru = torch.nn.GRU(*args,**kwargs)
        RnnWithDones.__init__(self, gru)