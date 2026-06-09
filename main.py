# main.py
import sys
import os
import csv
import pygame
import math
import random
import numpy as np
import torch
from datetime import datetime
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.settings import (
    WIDTH, HEIGHT, NUM_CARS, ACTIONS, MAX_SPEED, MIN_SPEED,
    in_wall, get_laser_distances, LABYRINTH_WALLS,
    START_X, START_Y, GOAL_X, GOAL_Y, WAYPOINTS
)
from agent.brain import Brain

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("🚗 RL Navigation - Professional DQN")
clock = pygame.time.Clock()

# Initialize Agent
brain = Brain(input_size=8, hidden_size=256, output_size=6)
generation = 1
total_successes = 0
highest_waypoint_ever = 0
game_speed = 1

# Record tracking
best_time_record = float('inf')  # Schnellste Zeit zum Ziel
best_cars_this_gen = []  # Top 5 beste Cars diese Generation

# Logging
LOG_FILE = "rewards.csv"
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        csv.writer(f).writerow([
            "generation", "avg_reward", "max_reward", "min_reward", 
            "successes", "highest_waypoint", "epsilon", "loss", "speed", "best_time"
        ])

def log_generation(gen, rewards, successes, highest_wp, epsilon, avg_loss, speed, best_time):
    if not rewards:
        return
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            gen,
            round(float(np.mean(rewards)), 4),
            round(float(np.max(rewards)), 4),
            round(float(np.min(rewards)), 4),
            successes,
            highest_wp,
            round(epsilon, 6),
            round(avg_loss, 4),
            speed,
            round(best_time, 2) if best_time != float('inf') else "N/A"
        ])

def get_state(x, y, angle, speed, target_wp):
    """Get normalized state vector"""
    lasers = get_laser_distances(x, y, angle)
    angle_to_wp = math.atan2(target_wp[1] - y, target_wp[0] - x)
    angle_diff = (angle_to_wp - angle + math.pi) % (2 * math.pi) - math.pi
    dist_to_goal = math.hypot(GOAL_X - x, GOAL_Y - y) / 900.0

    return np.array(lasers + [speed / MAX_SPEED, angle_diff / math.pi, dist_to_goal], dtype=np.float32)


class Car:
    """Vehicle Agent"""
    
    def __init__(self, car_id=0, inherited_genes=None):
        self.car_id = car_id
        self.color = (random.randint(80, 255), random.randint(100, 255), 255)
        self.inherited_genes = inherited_genes
        self.reset()

    def reset(self):
        self.x = START_X
        self.y = START_Y
        self.angle = math.pi / 2
        self.speed = 0.3
        self.steps = 0
        self.max_steps_allowed = 300
        self.is_dead = False
        self.reached_goal = False
        self.current_wp_idx = 1
        self.total_reward = 0.0
        self._pos_history = deque(maxlen=50)
        self.time_to_goal = None  # Zeit bis zum Ziel
        self.start_time = 0  # Wann ist das Auto gestartet

    def update(self):
        """Update car physics and agent logic"""
        if self.is_dead or self.reached_goal:
            return

        if self.start_time == 0:
            self.start_time = self.steps

        self.steps += 1
        target_wp = WAYPOINTS[self.current_wp_idx]
        state = get_state(self.x, self.y, self.angle, self.speed, target_wp)

        # Select action (with epsilon-greedy)
        action = brain.select_action(state, training=True)
        steer, throttle = ACTIONS[action]

        # Update angle
        self.angle += steer * 0.13

        # Update speed
        if throttle == 1:
            self.speed = min(MAX_SPEED, self.speed + 0.15)
        else:
            self.speed *= 0.92
        self.speed = max(MIN_SPEED, self.speed)

        # Calculate next position
        nx = self.x + math.cos(self.angle) * self.speed
        ny = self.y + math.sin(self.angle) * self.speed

        reward = 0.0
        done = False

        # Check collision
        if in_wall(nx, ny):
            reward = -3.0
            self.is_dead = True
            done = True
        else:
            self.x, self.y = nx, ny
            reward += 0.05  # Step reward

            # Waypoint reach
            dist_to_wp = math.hypot(self.x - target_wp[0], self.y - target_wp[1])
            if dist_to_wp < 40:
                wp_bonus = 5.0 + self.current_wp_idx * 2.0
                reward += wp_bonus
                self.max_steps_allowed += 120

                if self.current_wp_idx < len(WAYPOINTS) - 1:
                    self.current_wp_idx += 1
                else:
                    self.reached_goal = True
                    self.time_to_goal = self.steps - self.start_time
                    reward += 20.0
                    done = True
                    global total_successes, best_time_record
                    total_successes += 1
                    
                    # Record update
                    if self.time_to_goal < best_time_record:
                        best_time_record = self.time_to_goal

            # Track position history
            self._pos_history.append((self.x, self.y))
            
            # Punish stuck behavior
            if len(self._pos_history) == 50:
                dx = self._pos_history[-1][0] - self._pos_history[0][0]
                dy = self._pos_history[-1][1] - self._pos_history[0][1]
                movement = math.hypot(dx, dy)
                if movement < 10:
                    reward -= 2.0

        # Timeout
        if self.steps > self.max_steps_allowed and not self.reached_goal:
            self.is_dead = True
            done = True
            reward -= 1.5

        self.total_reward += reward

        # Get next state
        ns_target_wp = WAYPOINTS[min(self.current_wp_idx, len(WAYPOINTS) - 1)]
        next_state = get_state(self.x, self.y, self.angle, self.speed, ns_target_wp)

        # Store in memory
        brain.remember(state, action, reward, next_state, done)

    def draw(self, surface):
        if self.is_dead or self.reached_goal:
            return
        pygame.draw.circle(surface, self.color, (int(self.x), int(self.y)), 11)
        fx = self.x + math.cos(self.angle) * 16
        fy = self.y + math.sin(self.angle) * 16
        pygame.draw.line(surface, (255, 60, 60), (int(self.x), int(self.y)), (int(fx), int(fy)), 3)


# ==================== MAIN LOOP ====================

# Erstelle initiale Population
cars = [Car(i) for i in range(NUM_CARS)]
generation_losses = deque(maxlen=10)

running = True
start_time = datetime.now()

print(f"🚀 Starting training with {NUM_CARS} cars...")
print(f"📊 Logging to: {LOG_FILE}")
print(f"💾 Checkpoints: {CHECKPOINT_DIR}")
print(f"🏆 Record tracking enabled - Zeit zum Ziel wird tracked!")
print(f"👨‍👩‍👧‍👦 Top 5 beste Cars werden in nächster Generation repliziert")

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_1:
                game_speed = 1
            elif event.key == pygame.K_2:
                game_speed = 5
            elif event.key == pygame.K_3:
                game_speed = 20
            elif event.key == pygame.K_s:
                brain.save(f"{CHECKPOINT_DIR}/model_gen_{generation}.pth")
            elif event.key == pygame.K_l:
                brain.load(f"{CHECKPOINT_DIR}/model_gen_{generation}.pth")

    # Simulation steps
    for _ in range(game_speed):
        # Update all cars
        for car in cars:
            car.update()

        # Check if ALL cars are dead or reached goal - ERST DANN NEUER GENERATION
        if all(car.is_dead or car.reached_goal for car in cars):
            # Train on batch
            losses = []
            buffer_size = len(brain.replay_buffer)
            
            # Dynamisch angepasste Training-Iterationen basierend auf Buffer-Größe
            if buffer_size > 50000:
                train_iterations = 60
            elif buffer_size > 10000:
                train_iterations = 40
            else:
                train_iterations = 20
            
            for _ in range(train_iterations):
                loss = brain.train_batch(batch_size=32)
                if loss > 0:
                    losses.append(loss)

            avg_loss = np.mean(losses) if losses else 0.0
            generation_losses.append(avg_loss)
            
            # Decay epsilon
            brain.decay_epsilon()
            
            # Garbage collection für GPU Memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Logging
            gen_rewards = [c.total_reward for c in cars]
            for car in cars:
                if car.current_wp_idx > highest_waypoint_ever:
                    highest_waypoint_ever = car.current_wp_idx

            log_generation(
                generation, gen_rewards, total_successes, 
                highest_waypoint_ever, brain.epsilon, avg_loss, game_speed, best_time_record
            )

            # ============= TOP 5 BESTE CARS SPEICHERN =============
            # Sortiere Cars nach Reward (beste zuerst)
            sorted_cars = sorted(cars, key=lambda c: c.total_reward, reverse=True)
            top_5_cars = sorted_cars[:5]
            best_cars_this_gen = top_5_cars
            
            # Console output mit TOP 5 Info
            elapsed = (datetime.now() - start_time).total_seconds()
            top_5_rewards = [f"{c.total_reward:.1f}" for c in best_cars_this_gen]
            time_str = f"{best_time_record:.0f}s" if best_time_record != float('inf') else "N/A"
            
            print(f"[Gen {generation:4d}] Reward: {np.mean(gen_rewards):7.2f} | "
                  f"Success: {total_successes:3d} | WP: {highest_waypoint_ever:d}/{len(WAYPOINTS)-1} | "
                  f"Eps: {brain.epsilon:.4f} | Loss: {avg_loss:.4f} | "
                  f"Top5: {top_5_rewards} | 🏆 Record: {time_str} | Time: {elapsed:.0f}s")

            # Save model every 50 generations
            if generation % 50 == 0:
                brain.save(f"{CHECKPOINT_DIR}/model_gen_{generation}.pth")

            # ============= NÄCHSTE GENERATION MIT TOP 5 =============
            # Erstelle neue Population: Top 5 + 45 neue
            new_cars = []
            
            # Kopiere die besten 5 Cars (mit leicht veränderter Farbe zum Unterscheiden)
            for i, best_car in enumerate(best_cars_this_gen):
                new_car = Car(i, inherited_genes=best_car.inherited_genes)
                # Helle Farbe für Elite Cars
                new_car.color = (255, 100 + i * 30, 100 + i * 30)
                new_cars.append(new_car)
            
            # Fülle Rest mit neuen zufälligen Cars
            for i in range(5, NUM_CARS):
                new_car = Car(i)
                new_cars.append(new_car)
            
            cars = new_cars
            generation += 1

    # Render
    screen.fill((25, 25, 30))
    
    # Draw waypoints
    for i in range(len(WAYPOINTS) - 1):
        pygame.draw.line(screen, (0, 120, 255), WAYPOINTS[i], WAYPOINTS[i + 1], 3)
        pygame.draw.circle(screen, (0, 200, 255), WAYPOINTS[i], 6)

    # Draw walls
    for wall in LABYRINTH_WALLS:
        pygame.draw.rect(screen, (220, 220, 220), wall)

    # Draw goal
    pygame.draw.circle(screen, (0, 255, 100), (GOAL_X, GOAL_Y), 18)

    # Draw cars
    for car in cars:
        car.draw(screen)

    # UI Text
    font_large = pygame.font.SysFont("Arial", 18, bold=True)
    font_small = pygame.font.SysFont("Arial", 14)

    screen.blit(font_large.render(f"Generation: {generation}", True, (255, 255, 255)), (15, 15))
    screen.blit(font_small.render(f"Live: {sum(not (c.is_dead or c.reached_goal) for c in cars)}/{NUM_CARS}", True, (0, 255, 255)), (15, 38))
    screen.blit(font_small.render(f"Best WP: {highest_waypoint_ever}/{len(WAYPOINTS)-1}", True, (255, 215, 0)), (15, 58))
    screen.blit(font_small.render(f"Successes: {total_successes}", True, (0, 255, 100)), (15, 78))
    screen.blit(font_small.render(f"Epsilon: {brain.epsilon:.4f}", True, (100, 200, 255)), (15, 98))
    
    # Record time display
    if best_time_record != float('inf'):
        record_text = f"🏆 Record: {best_time_record:.0f} steps"
        screen.blit(font_small.render(record_text, True, (255, 215, 0)), (15, 118))
    
    screen.blit(font_small.render(f"Speed: {game_speed}x", True, (255, 100, 100) if game_speed > 1 else (180, 180, 180)), (15, 138))
    screen.blit(font_small.render(f"Buffer: {len(brain.replay_buffer)}", True, (200, 100, 255)), (15, 158))
    
    # Elite cars indicator
    elite_count = sum(1 for c in cars if c.color[1] > 100)
    screen.blit(font_small.render(f"Elite: {elite_count}/5", True, (255, 200, 100)), (15, 178))

    pygame.display.flip()
    clock.tick(60)

pygame.quit()
print(f"✅ Training finished!")
print(f"📊 Total successes: {total_successes}")
print(f"🏆 Best time record: {best_time_record:.0f} steps" if best_time_record != float('inf') else "🏆 Best time record: N/A")
