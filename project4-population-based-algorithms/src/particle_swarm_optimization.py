import numpy as np

from src.neural_network_population_trained import NeuralNetwork

def particle_swarm_optimization(network: NeuralNetwork, X, y, 
        pop_size: int = 20, inertia: float = 0.7, cognitive_update_rate: float = 1.5, 
        social_update_rate: float = 1.5, n: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)

    population = initialize_population(network.layer_sizes, pop_size, rng) # Gaussian Distribution - LeCun Initialization
    n_weights = population.shape[1]

    velocity= np.zeros_like(population)


    pop_fit = evaluate_fitness(population, network, X, y)

    # The personal best starts as the current position of each particle.evaluate_fitness
    pbest = population.copy()
    pbest_fit = pop_fit.copy()

    # The global best is the top most fit particle.
    best_idx = np.argmin(pop_fit)
    gbest = population[best_idx].copy()
    gbest_fit = pop_fit[best_idx]

    # The convergence log for the report
    network.convergence_history = [float(min(pop_fit))]


    """
    repeat
        for each particle i = 1,...,n_s do
            // set the personal best position
            if f(x_i) < f(y_i) then
                y_i = x_i
            end
            // set the global best position
            if f(y_i) < f(g) then
                g = y_i
            end
        end
        for each particle i = 1,...,n_s do
            update the velocity
            update the position
        end
    until stopping condition is true
    """

    for _ in range(n):
        for i in range(pop_size):
            if pop_fit[i] < pbest_fit[i]:
                pbest[i] = population[i]
                pop_fit[i] = pop_fit[i]
            if pbest_fit[i] < gbest_fit:
                gbest = pbest[i].copy()
                gbest_fit = pbest_fit[i]

        for i in range(pop_size):
            r1 = rng.random(n_weights)
            r2 = rng.random(n_weights)

            velocity[i] = (inertia * velocity[i] +
                           cognitive_update_rate * r1 * (pbest[i] - population[i]) +
                           social_update_rate * r2 * (gbest - population[i]))
            population[i] = population[i] + velocity[i]
            pop_fit[i] = network.fitness(population[i], X, y)

        network.convergence_history.append(float(min(pop_fit)))

    network.set_weights(population[np.argmin(pop_fit)])
    return population, pop_fit


def initialize_population(layer_sizes, pop_size, rng):
    segments = []
    for i in range(len(layer_sizes) - 1):
        n_in, n_out = layer_sizes[i], layer_sizes[i + 1]
        sd = 1.0 / np.sqrt(n_in)  # Standard deviation for Gaussian initialization
        W = rng.normal(0.0, sd, size=(pop_size, n_in * n_out))
        b = rng.normal(0.0, sd, size=(pop_size, n_out))
        segments += [W, b]
    return np.hstack(segments)


def evaluate_fitness(population, network, X, y):
    fitness = np.zeros(population.shape[0])
    for i in range(population.shape[0]):
        fitness[i] = network.fitness(population[i], X, y)
    return fitness