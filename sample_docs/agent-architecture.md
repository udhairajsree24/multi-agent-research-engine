# Agent architecture notes

An AI agent is a loop, not a single prompt: goal, plan, tool call,
observe the result, replan if needed, then answer.

The observe step is where reliability comes from. An agent that checks
whether retrieval actually returned the needed sections, and searches
again when it did not, beats a fancier model that trusts the first result.

Tool calling needs a registry with schemas so the planner knows what
each tool accepts, and dispatch must turn tool failures into
observations the agent can react to instead of crashing the run.
