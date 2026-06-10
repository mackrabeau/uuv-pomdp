
from environment import Environment
from config import POMDPConfig
from agent import Agent
import numpy as np

np.set_printoptions(precision=4, suppress=True)

seeds = [42,1,2,3]

sum_bad, sum_good = 0, 0

for i in range(len(seeds)):
    
    print(f"Test {i}")

    config = POMDPConfig(n=10, r=5, epsilon=0.01, slip_prob = 0.01, seed=seeds[i])
    config.__post_init__()

    for use_pos_update in [True, False]:

        config.use_pos_update = use_pos_update
        env = Environment(config)

        action = config.actions[0] 

        print("====== ACTUAL GRID =======")
        print(env.grid)

        for j in range(80):
            
            observation = env.create_observations()
            env.agent.update_belief(observation, action)

            final_belief = np.argmax(env.agent.mine_belief, axis=2)

            # print(f"====== OBSERVED GRID {j} =======")
            # print(final_belief)

            action = env.agent.get_action()

            env.transition(action)

        final_belief = np.argmax(env.agent.mine_belief, axis=2)

        print("====== FINAL OBSERVED GRID =======")
        print(final_belief)

        if use_pos_update:
            sum_good += np.sum(env.grid != final_belief)
        else:
            sum_bad += np.sum(env.grid != final_belief)


print(f"FINAL AVERAGE (update pos vs update):{sum_good / len(seeds)}, {sum_bad / len(seeds)}")