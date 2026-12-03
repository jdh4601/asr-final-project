"""Single-process Baum-Welch and Viterbi for the course HMM format."""

# [AI 도움] OpenAI Codex로 제공 HMM의 전향·후향 및 비터비 연산을 NumPy 배열로 계산했다.
import numpy as np


class GaussianBank:
    def __init__(self, hmm):
        self.means = np.array([[part["mu"] for part in state] for unit in hmm.pdf for state in unit])
        self.precision = 1 / np.array([[part["var"] for part in state] for unit in hmm.pdf for state in unit])
        self.offset = np.array([
            [np.log(max(part["weight"], 1e-300)) - 0.5 * part["gConst"] for part in state]
            for unit in hmm.pdf for state in unit
        ])
        self.transitions = np.asarray(hmm.trans).reshape(-1, 2)
        self.linear = self.precision * self.means
        self.constant = self.offset - 0.5 * (self.means * self.linear).sum(axis=2)

    def components(self, features, states):
        diff = features[:, None, None, :] - self.means[states]
        distance = np.einsum("tsmd,smd->tsm", diff * diff, self.precision[states])
        return self.offset[states] - 0.5 * distance, diff

    def emissions(self, features):
        linear = np.einsum("td,smd->tsm", features, self.linear)
        quadratic = np.einsum("td,smd->tsm", features * features, self.precision)
        return np.logaddexp.reduce(self.constant + linear - 0.5 * quadratic, axis=2)


def states_for(label, count):
    return (np.asarray(label)[:, None] * count + np.arange(count)).ravel()


def forward_backward(emissions, transitions):
    loop, advance = transitions.T
    alpha = np.full_like(emissions, -np.inf)
    beta = np.full_like(emissions, -np.inf)
    alpha[0, 0] = emissions[0, 0]
    beta[-1, -1] = 0
    for frame in range(1, len(emissions)):
        previous = alpha[frame - 1]
        alpha[frame] = previous + loop
        alpha[frame, 1:] = np.logaddexp(alpha[frame, 1:], previous[:-1] + advance[:-1])
        alpha[frame] += emissions[frame]
    for frame in range(len(emissions) - 2, -1, -1):
        next_frame = beta[frame + 1] + emissions[frame + 1]
        beta[frame] = next_frame + loop
        beta[frame, :-1] = np.logaddexp(beta[frame, :-1], next_frame[1:] + advance[:-1])
    return alpha, beta


def log_count(value, zero):
    return np.log(value) if value > 0 else zero


def train_iteration(hmm, utterances):
    bank = GaussianBank(hmm)
    mass = np.zeros_like(bank.offset)
    occupancy = np.zeros(len(mass))
    moments = np.zeros_like(bank.means)
    deviations = np.zeros_like(moments)
    transition_counts = np.zeros_like(bank.transitions)
    likelihood = 0.0
    for features, label in utterances:
        states = states_for(label, hmm.num_states)
        component, diff = bank.components(features, states)
        emissions = np.logaddexp.reduce(component, axis=2)
        transitions = bank.transitions[states]
        alpha, beta = forward_backward(emissions, transitions)
        prob = alpha[-1, -1]
        if not np.isfinite(prob):
            raise ValueError("Observation sequence cannot reach the final state")
        likelihood += prob
        gamma = alpha + beta - prob
        posterior = np.exp(gamma[:, :, None] + component - emissions[:, :, None])
        np.add.at(mass, states, posterior.sum(axis=0))
        np.add.at(occupancy, states, np.exp(gamma).sum(axis=0))
        np.add.at(moments, states, np.einsum("tsm,td->smd", posterior, features))
        np.add.at(deviations, states, np.einsum("tsm,tsmd->smd", posterior, diff * diff))
        arriving = emissions[1:] + beta[1:]
        loop = alpha[:-1] + transitions[:, 0] + arriving - prob
        advance = alpha[:-1, :-1] + transitions[:-1, 1] + arriving[:, 1:] - prob
        np.add.at(transition_counts[:, 0], states, np.exp(loop).sum(axis=0))
        np.add.at(transition_counts[:, 1], states[:-1], np.exp(advance).sum(axis=0))

    hmm.reset_accumulators()
    for flat_state in range(len(mass)):
        unit, state = divmod(flat_state, hmm.num_states)
        counts = transition_counts[flat_state]
        trans = hmm.trans_accumulators[unit][state]
        trans["num"] = np.array([log_count(n, hmm.LZERO) for n in counts])
        trans["den"] = log_count(counts.sum(), hmm.LZERO)
        for mix, part in enumerate(hmm.pdf_accumulators[unit][state]):
            total = log_count(mass[flat_state, mix], hmm.LZERO)
            part["mu"] = {"num": moments[flat_state, mix], "den": total}
            part["var"] = {"num": deviations[flat_state, mix], "den": total}
            part["weight"] = {"num": total, "den": log_count(occupancy[flat_state], hmm.LZERO)}
    hmm.update_parameters()
    return likelihood / len(utterances)


class Decoder:
    def __init__(self, hmm, lexicon):
        self.bank = GaussianBank(hmm)
        self.words = [entry["word"] for entry in lexicon]
        paths = [states_for(entry["int"], hmm.num_states) for entry in lexicon]
        self.ends = np.asarray([len(path) - 1 for path in paths])
        self.states = np.zeros((len(paths), int(self.ends.max()) + 1), dtype=int)
        for row, path in zip(self.states, paths):
            row[:len(path)] = path
        self.loop = self.bank.transitions[self.states, 0]
        self.advance = self.bank.transitions[self.states[:, :-1], 1]

    def score(self, features):
        emissions = self.bank.emissions(features)[:, self.states]
        previous = np.full(self.states.shape, -np.inf)
        previous[:, 0] = emissions[0, :, 0]
        for frame in emissions[1:]:
            current = previous + self.loop
            current[:, 1:] = np.maximum(current[:, 1:], previous[:, :-1] + self.advance)
            previous = current + frame
        return previous[np.arange(len(self.words)), self.ends]
