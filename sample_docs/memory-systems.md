# Memory systems for agents

Short-term memory is the rolling context window of the current run:
messages, tool observations, and reflections, bounded by a budget.

Episodic memory stores finished runs so the agent can recall similar
past tasks. Production systems embed episodes in a vector store;
keyword overlap is a dependency-free stand-in with the same interface.

Reflection memory records why an attempt failed, so the next plan
addresses the critic's feedback instead of repeating the mistake.
