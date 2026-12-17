"""
Overview:
    This code implements the Monte Carlo Tree Search (MCTS) algorithm with the integration of neural networks.
    The Node class represents a node in the Monte Carlo tree and implements the basic functionalities expected in a node.
    The MCTS class implements the specific search functionality and provides the optimal action through the ``get_next_action`` method.
    Compared to traditional MCTS, the introduction of value networks and policy networks brings several advantages.
    During the expansion of nodes, it is no longer necessary to explore every single child node, but instead,
    the child nodes are directly selected based on the prior probabilities provided by the neural network.
    This reduces the breadth of the search. When estimating the value of leaf nodes, there is no need for a rollout;
    instead, the value output by the neural network is used, which saves the depth of the search.
"""

import copy
import math
from typing import List, Tuple, Union, Callable, Type, Dict, Any

import numpy as np
import torch
import torch.nn as nn
from ding.envs import BaseEnv
from easydict import EasyDict

from .minimax import MinMaxStats


class Node(object):
    """
    Overview:
        A class for a node in a Monte Carlo Tree. The properties of this class store basic information about the node,
        such as its parent node, child nodes, and the number of times the node has been visited.
        The methods of this class implement basic functionalities that a node should have, such as propagating the value back,
        checking if the node is the root node, and determining if it is a leaf node.
    """

    def __init__(self, parent: "Node" = None, prior_p: float = 1.0) -> None:
        """
        Overview:
            Initialize a Node object.
        Arguments:
            - parent (:obj:`Node`): The parent node of the current node.
            - prior_p (:obj:`Float`): The prior probability of selecting this node.
        """
        # The parent node.
        self._parent = parent
        # A dictionary representing the children of the current node. The keys are the actions, and the values are
        # the child nodes.
        self._children = {}
        # The number of times this node has been visited.
        self._visit_count = 0
        # The sum of the values of all child nodes of this node.
        self._value_sum = 0
        # The prior probability of selecting this node.
        self.prior_p = prior_p

    @property
    def value(self) -> float:
        """
        Overview:
            The value of the current node.
        Returns:
            - output (:obj:`Int`): Current value, used to compute ucb score.
        """
        # Computes the average value of the current node.
        if self._visit_count == 0:
            return 0
        return self._value_sum / self._visit_count

    def update(self, value: float) -> None:
        """
        Overview:
            Update the current node information, such as ``_visit_count`` and ``_value_sum``.
        Arguments:
            - value (:obj:`Float`): The value of the node.
        """
        # Updates the number of times this node has been visited.
        self._visit_count += 1
        # Updates the sum of the values of all child nodes of this node.
        self._value_sum += value

    def update_recursive(self, leaf_value: float, negate: bool = True, min_max_stats: "MinMaxStats" = None) -> None:
        """
        Overview:
            Update node information recursively.
            The same game state has opposite values in the eyes of two players playing against each other.
            The value of a node is evaluated from the perspective of the player corresponding to its parent node.
            In self-play mode, because the player corresponding to a node changes every step during the backpropagation process,
            the value needs to be negated once.
            In play-with-bot mode or single-player mode, since all nodes correspond to the same player,
            the value does not need to be negated.

        Arguments:
            - leaf_value (:obj:`Float`): The value of the node.
            - negate (:obj:`bool`): Whether to negate the value during backpropagation.
            - min_max_stats (:obj:`MinMaxStats`): If given, track the mean Q of every node on the backup path,
              so that the UCB value term can be normalized to [0, 1] (MuZero-style).
        """
        # Update the current node's information.
        self.update(leaf_value)
        if min_max_stats is not None:
            min_max_stats.update(self.value)
        # If the current node is the root node, return.
        if self.is_root():
            return
        # Update the parent node's information recursively.
        # If negate is True, the perspective of evaluation has changed, so the value needs to be negated.
        self._parent.update_recursive(-leaf_value if negate else leaf_value, negate, min_max_stats)

    def is_leaf(self) -> bool:
        """
        Overview:
            Check if the current node is a leaf node or not.
        Returns:
            - output (:obj:`Bool`): If self._children is empty, it means that the node has not
            been expanded yet, which indicates that the node is a leaf node.
        """
        # Returns True if the node is a leaf node (i.e., has no children), and False otherwise.
        return self._children == {}

    def is_root(self) -> bool:
        """
        Overview:
            Check if the current node is a root node or not.
        Returns:
            - output (:obj:`Bool`): If the node does not have a parent node,
            then it is a root node.
        """
        return self._parent is None

    @property
    def parent(self) -> "Node":
        """
        Overview:
            Get the parent node of the current node.
        Returns:
            - output (:obj:`Node`): The parent node of the current node.
        """
        return self._parent

    @property
    def children(self) -> Dict[int, "Node"]:
        """
        Overview:
            Get the dictionary of children nodes of the current node.
        Returns:
            - output (:obj:`dict`): A dictionary representing the children of the current node.
        """
        return self._children

    @property
    def visit_count(self) -> int:
        """
        Overview:
            Get the number of times the current node has been visited.
        Returns:
            - output (:obj:`Int`): The number of times the current node has been visited.
        """
        return self._visit_count


class MCTS(object):
    """
    Overview:
        A class for Monte Carlo Tree Search (MCTS). The methods in this class implement the steps involved in MCTS, such as selection and expansion.
        Based on this, the ``_simulate`` method is used to traverse from the root node to a leaf node.
        Finally, by repeatedly calling ``_simulate`` through ``get_next_action``, the optimal action is obtained.
    """

    def __init__(self, cfg: EasyDict, simulate_env: Type[BaseEnv]) -> None:
        """
        Overview:
            Initializes the MCTS process.
        Arguments:
            - cfg (:obj:`EasyDict`): A dictionary containing the configuration parameters for the MCTS process.
        """
        # Stores the configuration parameters for the MCTS search process.
        self._cfg = cfg

        # The maximum number of moves allowed in a game.
        self._max_moves = self._cfg.get('max_moves', 512)  # for chess and shogi, 722 for Go.
        # The number of simulations to run for each move.
        self._num_simulations = self._cfg.get('num_simulations', 800)

        # UCB formula
        self._pb_c_base = self._cfg.get('pb_c_base', 19652)  # 19652
        self._pb_c_init = self._cfg.get('pb_c_init', 1.25)  # 1.25

        # Root prior exploration noise.
        self._root_dirichlet_alpha = self._cfg.get(
            'root_dirichlet_alpha', 0.3
        )  # 0.3  # for chess, 0.03 for Go and 0.15 for shogi.
        self._root_noise_weight = self._cfg.get('root_noise_weight', 0.25)

        # MuZero-style min-max Q-normalization (see ptree_mz.compute_ucb_score). When enabled,
        # the value term of the UCB score is rescaled to [0, 1] with the min/max Q observed in
        # the current search tree, and unvisited children start from the parent's mean Q instead
        # of 0. Raw Q (the default) is only calibrated for returns in [-1, 1] as in board games.
        self._use_minmax_qnorm = self._cfg.get('use_minmax_qnorm', False)
        print(f"[ptree_az MCTS] min-max Q-normalization: {'ENABLED' if self._use_minmax_qnorm else 'DISABLED'}")
        self._min_max_stats = MinMaxStats()

        self.simulate_env = simulate_env

    def get_next_action(
            self,
            state_config_for_simulate_env_reset: Dict[str, Any],
            policy_forward_fn: Callable,
            temperature: float = 1.0,
            sample: bool = True
    ) -> Tuple[int, List[float]]:
        """
        Overview:
            Get the next action to take based on the current state of the game.
        Arguments:
            - state_config_for_simulate_env_reset (:obj:`Dict`): The config of state when reset the env.
            - policy_forward_fn (:obj:`Function`): The Callable to compute the action probs and state value.
            - temperature (:obj:`Float`): The exploration temperature.
            - sample (:obj:`Bool`): Whether to sample an action from the probabilities or choose the most probable action.
        Returns:
            - action (:obj:`Int`): The selected action to take.
            - action_probs (:obj:`List`): The output probability of each action.
        """

        # Create a new root node for the MCTS search.
        root = Node()

        self.simulate_env.reset(
            start_player_index=state_config_for_simulate_env_reset.get('start_player_index', 0),
            init_state=state_config_for_simulate_env_reset.get('init_state', None),
        )
        # Expand the root node by adding children to it.
        self._expand_leaf_node(root, self.simulate_env, policy_forward_fn)

        # Add Dirichlet noise to the root node's prior probabilities to encourage exploration.
        if sample:
            self._add_exploration_noise(root)

        # Fresh normalization statistics for this search tree.
        self._min_max_stats = MinMaxStats()

        # Perform MCTS search for a fixed number of iterations.
        for n in range(self._num_simulations):
            # Initialize the simulated environment and reset it to the root node.
            self.simulate_env.reset(
                start_player_index=state_config_for_simulate_env_reset.get('start_player_index', 0),
                init_state=state_config_for_simulate_env_reset.get('init_state', None),
            )
            # Set the battle mode adopted by the environment during the MCTS process.
            # In ``self_play_mode``, when the environment calls the step function once, it will play one move based on the incoming action.
            # In ``play_with_bot_mode``, when the step function is called, it will play one move based on the incoming action,
            # and then it will play another move based on the action generated by the built-in bot in the environment, which means two moves in total.
            # Therefore, in the MCTS process, except for the terminal nodes, the player corresponding to each node is the same player as the root node.
            self.simulate_env.battle_mode = self.simulate_env.battle_mode_in_simulation_env
            self.simulate_env.render_mode = None
            # Run the simulation from the root to a leaf node and update the node values along the way.
            self._simulate(root, self.simulate_env, policy_forward_fn)

        # Get the visit count for each possible action at the root node.
        action_visits = []
        for action in range(self.simulate_env.action_space.n):
            if action in root.children:
                action_visits.append((action, root.children[action].visit_count))
            else:
                action_visits.append((action, 0))

        # Unpack the tuples in action_visits list into two separate tuples: actions and visits.
        actions, visits = zip(*action_visits)

        # Calculate the action probabilities based on the visit counts and temperature.
        # When the visit count of a node is 0, then the corresponding action probability will be 0 in order to prevent the selection of illegal actions.
        visits_t = torch.as_tensor(visits, dtype=torch.float32)
        visits_t = torch.pow(visits_t, 1 / temperature)
        action_probs = (visits_t / visits_t.sum()).numpy()

        # Choose the next action to take based on the action probabilities.
        if sample:
            action = np.random.choice(actions, p=action_probs)
        else:
            action = actions[np.argmax(action_probs)]

        # Return the selected action and the output probability of each action.
        return action, action_probs

    def get_next_actions_batch(
            self,
            state_configs: List[Dict[str, Any]],
            policy_value_func_batch: Callable,
            temperature: float = 1.0,
            sample: bool = True,
            simulate_env_list: List[Type[BaseEnv]] = None,
    ) -> List[Tuple[int, List[float], Node]]:
        """
        Overview:
            Batch counterpart of ``get_next_action`` with the same API as the ctree
            ``MCTS.get_next_actions_batch``: one independent search tree per environment,
            with the policy-value network evaluated in a single batched call across
            environments at root expansion and at each simulation's leaf expansion.
            Leaf evaluation and backup follow the same semantics as ``_simulate``.
        Arguments:
            - state_configs (:obj:`List[Dict]`): Per-env reset config with ``start_player_index`` and ``init_state``.
            - policy_value_func_batch (:obj:`Function`): Callable mapping a list of envs to a list of \
                (action_probs_dict, value) tuples via one batched network forward.
            - temperature (:obj:`Float`): The exploration temperature applied to root visit counts.
            - sample (:obj:`Bool`): Whether to sample the action from the visit distribution or take the argmax.
            - simulate_env_list (:obj:`List`): One simulation env per entry in ``state_configs``.
        Returns:
            - results (:obj:`List[Tuple[int, List[float], Node]]`): Per-env (action, action_probs, root) tuples.
        """
        batch_size = len(state_configs)

        def _reset_to_root(index: int) -> None:
            simulate_env_list[index].reset(
                start_player_index=state_configs[index].get('start_player_index', 0),
                init_state=state_configs[index].get('init_state', None),
            )

        def _expand_with_probs(node: Node, env: Type[BaseEnv], action_probs_dict: Dict[int, float]) -> None:
            # set: O(1) membership (a list scan is O(n_actions), x49 slower under angled 2520 actions)
            legal_actions = set(env.legal_actions)
            for action, prior_p in action_probs_dict.items():
                if action in legal_actions:
                    node.children[action] = Node(parent=node, prior_p=prior_p)

        # Expand all root nodes with a single batched network call.
        roots = [Node() for _ in range(batch_size)]
        # Fresh normalization statistics, one per search tree.
        min_max_stats_list = [MinMaxStats() for _ in range(batch_size)]
        for i in range(batch_size):
            _reset_to_root(i)
        root_results = policy_value_func_batch(list(simulate_env_list[:batch_size]))
        for i in range(batch_size):
            _expand_with_probs(roots[i], simulate_env_list[i], root_results[i][0])
            if sample:
                self._add_exploration_noise(roots[i])

        for n in range(self._num_simulations):
            # Phase 1: traverse every tree from its root to a leaf without any network call.
            leaves = []
            for i in range(batch_size):
                _reset_to_root(i)
                simulate_env_list[i].battle_mode = simulate_env_list[i].battle_mode_in_simulation_env
                # _select_child reads self._min_max_stats, so point it at this tree's statistics.
                self._min_max_stats = min_max_stats_list[i]
                node = roots[i]
                while not node.is_leaf():
                    action, node = self._select_child(node, simulate_env_list[i])
                    if action is None:
                        break
                    simulate_env_list[i].step(action)
                result = simulate_env_list[i].get_done_winner()
                if len(result) == 2:
                    done, winner = result
                    eval_return_current_player = None
                else:
                    done, winner, _, eval_return_current_player = result
                # net_value placeholder (last slot) is filled in Phase 2 for unfinished leaves.
                leaves.append([node, done, winner, eval_return_current_player, None])

            # Phase 2: expand all unfinished leaves with a single batched network call.
            unfinished = [i for i in range(batch_size) if not leaves[i][1]]
            if len(unfinished) > 0:
                expand_results = policy_value_func_batch([simulate_env_list[i] for i in unfinished])
                for idx, i in enumerate(unfinished):
                    action_probs_dict, net_value = expand_results[idx]
                    _expand_with_probs(leaves[i][0], simulate_env_list[i], action_probs_dict)
                    leaves[i][4] = net_value

            # Phase 3: compute leaf values and backup, mirroring ``_simulate`` exactly.
            for i in range(batch_size):
                node, done, winner, eval_return_current_player, net_value = leaves[i]
                simulate_env = simulate_env_list[i]
                if not done:
                    leaf_value = net_value
                else:
                    if hasattr(simulate_env, 'non_zero_sum') and simulate_env.non_zero_sum:
                        # NOTE: for single-player game and non_zero_sum two-player game, the terminal
                        # value is the real return accumulated in the simulation since the root reset.
                        leaf_value = eval_return_current_player
                    else:
                        if simulate_env.battle_mode_in_simulation_env == 'self_play_mode':
                            if winner == -1:
                                leaf_value = 0
                            else:
                                leaf_value = 1 if simulate_env.current_player == winner else -1
                        elif simulate_env.battle_mode_in_simulation_env == 'play_with_bot_mode':
                            if winner == -1:
                                leaf_value = 0
                            elif winner == 1:
                                leaf_value = 1
                            elif winner == 2:
                                leaf_value = -1

                if simulate_env.battle_mode_in_simulation_env in ['play_with_bot_mode', 'single_player_mode']:
                    node.update_recursive(leaf_value, negate=False, min_max_stats=min_max_stats_list[i])
                elif simulate_env.battle_mode_in_simulation_env == 'self_play_mode':
                    node.update_recursive(-leaf_value, negate=True, min_max_stats=min_max_stats_list[i])

        # Convert root visit counts to action distributions and select the actions.
        results = []
        for i in range(batch_size):
            action_visits = []
            for action in range(simulate_env_list[i].action_space.n):
                if action in roots[i].children:
                    action_visits.append((action, roots[i].children[action].visit_count))
                else:
                    action_visits.append((action, 0))
            actions, visits = zip(*action_visits)
            visits_t = torch.as_tensor(visits, dtype=torch.float32)
            visits_t = torch.pow(visits_t, 1 / temperature)
            action_probs = (visits_t / visits_t.sum()).numpy()
            if sample:
                action = np.random.choice(actions, p=action_probs)
            else:
                action = actions[np.argmax(action_probs)]
            results.append((int(action), action_probs, roots[i]))

        return results

    def _simulate(self, node: Node, simulate_env: Type[BaseEnv], policy_forward_fn: Callable) -> None:
        """
        Overview:
            Run a single playout from the root to the leaf, getting a value at the leaf and propagating it back through its parents.
            State is modified in-place, so a deepcopy must be provided.
        Arguments:
            - node (:obj:`Class Node`): Current node when performing mcts search.
            - simulate_env (:obj:`Class BaseGameEnv`): The class of simulate env.
            - policy_forward_fn (:obj:`Function`): The Callable to compute the action probs and state value.
        """
        while not node.is_leaf():
            # Traverse the tree until the leaf node.
            action, node = self._select_child(node, simulate_env)
            # When there are no common elements in ``node.children`` and ``simulate_env.legal_actions``, action would be None, and we set the node to be a leaf node.
            if action is None:
                break
            simulate_env.step(action)

        result = simulate_env.get_done_winner()
        # Determine the output format based on the length of the result
        if len(result) == 2:
            done, winner = result
            eval_return_current_player = None
        else:
            done, winner, _, eval_return_current_player = result

        """
        in ``self_play_mode``, the leaf_value is calculated from the perspective of player ``simulate_env.current_player``.
        in ``play_with_bot_mode`` or single-player mode, the leaf_value is calculated from the perspective of the agent.
        """

        if not done:
            # The leaf_value here is obtained from the neural network. The perspective of this value is from the
            # player corresponding to the game state input to the neural network. For example, if the current_player
            # of the current node is player 1, the value output by the network represents the goodness of the current
            # game state from the perspective of player 1.
            leaf_value = self._expand_leaf_node(node, simulate_env, policy_forward_fn)
        else:
            if hasattr(simulate_env, 'non_zero_sum') and simulate_env.non_zero_sum:
                # NOTE: for single-player game and non_zero_sum two-player game
                leaf_value = eval_return_current_player
            else:
                if simulate_env.battle_mode_in_simulation_env == 'self_play_mode':
                    # In a tie game, the value corresponding to a terminal node is 0.
                    if winner == -1:
                        leaf_value = 0
                    else:
                        # To maintain consistency with the perspective of the neural network, the value of a terminal
                        # node is also calculated from the perspective of the current_player of the terminal node,
                        # which is convenient for subsequent updates.
                        leaf_value = 1 if simulate_env.current_player == winner else -1

                elif simulate_env.battle_mode_in_simulation_env == 'play_with_bot_mode':
                    # in ``play_with_bot_mode``, the leaf_value should be transformed to the perspective of player 1.
                    if winner == -1:
                        leaf_value = 0
                    elif winner == 1:
                        leaf_value = 1
                    elif winner == 2:
                        leaf_value = -1

        # Update value and visit count of nodes in this traversal.
        if simulate_env.battle_mode_in_simulation_env in ['play_with_bot_mode', 'single_player_mode']:
            node.update_recursive(leaf_value, negate=False, min_max_stats=self._min_max_stats)
        elif simulate_env.battle_mode_in_simulation_env == 'self_play_mode':
            # NOTE: e.g.
            #       to_play: 1  ---------->  2  ---------->  1  ----------> 2
            #         state: s1 ---------->  s2 ---------->  s3 ----------> s4
            #                                     action    node
            #                                            leaf_value
            # leaf_value is calculated from the perspective of player 1, leaf_value = value_func(s3),
            # but node.value should be the value of E[q(s2, action)], i.e. calculated from the perspective of player 2.
            # thus we add the negative when call update_recursive().
            node.update_recursive(-leaf_value, negate=True, min_max_stats=self._min_max_stats)

    def _select_child(self, node: Node, simulate_env: Type[BaseEnv]) -> Tuple[Union[int, float], Node]:
        """
        Overview:
            Select the child with the highest UCB score.
        Arguments:
            - node (:obj:`Class Node`): Current node.
        Returns:
            - action (:obj:`Int`): choose the action with the highest ucb score.
            - child (:obj:`Node`): the child node reached by executing the action with the highest ucb score.
        """
        action = None
        child = None
        best_score = -9999999
        # SPEED (results identical): ``legal_actions`` is a property that recomputes the full prune
        # mask on EVERY access, and it was read once PER CHILD; the env state does not change inside
        # this loop, so compute it once and use a set for O(1) membership.
        legal_actions = set(simulate_env.legal_actions)
        # Iterate over each child of the current node.
        for action_tmp, child_tmp in node.children.items():
            """
            Check if the action is present in the list of legal actions for the current environment.
            This check is relevant only when the agent is training in "play_with_bot_mode" and the bot's actions involve strong randomness.
            """
            if action_tmp in legal_actions:
                score = self._ucb_score(node, child_tmp)
                # Check if the score of the current child is higher than the best score so far.
                if score > best_score:
                    best_score = score
                    action = action_tmp
                    child = child_tmp
        # If there are no common elements in ``node.children`` and ``simulate_env.legal_actions``, we set the node itself to be a leaf node.
        if child is None:
            child = node  # child==None, node is leaf node in ``play_with_bot_mode``.

        return action, child

    def _expand_leaf_node(self, node: Node, simulate_env: Type[BaseEnv], policy_forward_fn: Callable) -> float:
        """
        Overview:
            expand the node with the policy_forward_fn.
        Arguments:
            - node (:obj:`Class Node`): current node when performing mcts search.
            - simulate_env (:obj:`Class BaseGameEnv`): the class of simulate env.
            - policy_forward_fn (:obj:`Function`): the Callable to compute the action probs and state value.
        Returns:
            - leaf_value (:obj:`Bool`): the leaf node's value.
        """
        # Call the policy_forward_fn function to compute the action probabilities and state value, and return a
        # dictionary and the value of the leaf node.
        action_probs_dict, leaf_value = policy_forward_fn(simulate_env)

        # SPEED (results identical): compute the legal set once, not once per action.
        legal_actions = set(simulate_env.legal_actions)
        # Traverse the action probability dictionary.
        for action, prior_p in action_probs_dict.items():
            # If the action is in the legal action list of the current environment, add the action as a child node of
            # the current node.
            if action in legal_actions:
                node.children[action] = Node(parent=node, prior_p=prior_p)
        # Return the value of the leaf node.
        return leaf_value

    def _ucb_score(self, parent: Node, child: Node) -> float:
        """
        Overview:
            Compute UCB score. The score for a node is based on its value, plus an exploration bonus based on the prior.
            For more details, please refer to this paper: http://gauss.ececs.uc.edu/Workshops/isaim2010/papers/rosin.pdf
            UCB = Q(s,a) + P(s,a) * sqrt(N(parent) / (1 + N(child))) * (c_1 + log((N(parent) + c_2 + 1) / c_2))
            - Q(s,a): value of a child node.
            - P(s,a): The prior of a child node.
            - N(parent): The number of the visiting of the parent node.
            - N(child): The number of the visiting of the child node.
            - c_1: a parameter given by self._pb_c_init to control the influence of the prior P(s,a) relative to the value Q(s,a).
            - c_2: a parameter given by self._pb_c_base to control the influence of the prior P(s,a) relative to the value Q(s,a).
        Arguments:
            - parent (:obj:`Class Node`): Current node.
            - child (:obj:`Class Node`): Current node's child.
        Returns:
            - score (:obj:`Float`): The UCB score.
        """
        # Compute the value of parameter pb_c using the formula of the UCB algorithm.
        pb_c = math.log((parent.visit_count + self._pb_c_base + 1) / self._pb_c_base) + self._pb_c_init
        pb_c *= math.sqrt(parent.visit_count) / (child.visit_count + 1)

        # Compute the UCB score by combining the prior score and value score.
        prior_score = pb_c * child.prior_p
        if self._use_minmax_qnorm:
            # MuZero-style value term (mirrors ptree_mz.compute_ucb_score): unvisited children
            # start from the parent's mean Q instead of 0, and Q is rescaled to [0, 1] with the
            # min/max observed in this search tree, so that pb_c_init keeps its intended
            # exploration strength for environments whose returns are not in [-1, 1].
            value_score = parent.value if child.visit_count == 0 else child.value
            value_score = self._min_max_stats.normalize(value_score)
            if value_score < 0:
                value_score = 0
            if value_score > 1:
                value_score = 1
        else:
            value_score = child.value
        return prior_score + value_score

    def _add_exploration_noise(self, node: Node) -> None:
        """
        Overview:
            Add exploration noise.
        Arguments:
            - node (:obj:`Class Node`): Current node.
        """
        # Get a list of actions corresponding to the child nodes.
        actions = list(node.children.keys())
        # Create a list of alpha values for Dirichlet noise.
        alpha = [self._root_dirichlet_alpha] * len(actions)
        # Generate Dirichlet noise using the alpha values.
        noise = np.random.dirichlet(alpha)
        # Compute the weight of the exploration noise.
        frac = self._root_noise_weight
        # Update the prior probability of each child node with the exploration noise.
        for a, n in zip(actions, noise):
            node.children[a].prior_p = node.children[a].prior_p * (1 - frac) + n * frac
