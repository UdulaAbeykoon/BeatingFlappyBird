import pygame
import torch
import torch.nn as nn
import random
import numpy as np

# --- Constants ---
SCREEN_WIDTH = 1200
SCREEN_HEIGHT = 800
FPS = 60

# Physics
GRAVITY = 0.6
JUMP_STRENGTH = -8
PIPE_SPEED = 5
PIPE_GAP = 150
PIPE_FREQUENCY = 1500  # Milliseconds

# Bird Settings
BIRD_X = 100
BIRD_RADIUS = 25

# Color Palettes
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
BG_COLOR_TOP = (135, 206, 235)    # Sky Blue
BG_COLOR_BOTTOM = (255, 255, 255) # Whiteish
PIPE_COLOR = (34, 139, 34)        # Forest Green
RED = (255, 50, 50)
BLUE = (50, 50, 255)
GREEN = (0, 255, 0) # For active nodes

# AI / GA Settings
POPULATION_SIZE = 50
INPUT_SIZE = 3
HIDDEN_SIZE = 6
OUTPUT_SIZE = 1
MUTATION_RATE = 0.2
MUTATION_STRENGTH = 0.5  # Standard deviation for Gaussian noise

# --- Neural Network ---
class Brain(nn.Module):
    def __init__(self):
        super(Brain, self).__init__()
        self.l1 = nn.Linear(INPUT_SIZE, HIDDEN_SIZE)
        self.relu = nn.ReLU()
        self.l2 = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE) # New second hidden layer
        self.l3 = nn.Linear(HIDDEN_SIZE, OUTPUT_SIZE)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.l1(x)
        out = self.relu(out)
        self.hidden1_activations = out.cpu().numpy()[0] # Store H1
        
        out = self.l2(out)
        out = self.relu(out) # ReLU for second hidden layer too
        self.hidden2_activations = out.cpu().numpy()[0] # Store H2
        
        out = self.l3(out)
        out = self.sigmoid(out)
        return out

    def mutate(self):
        with torch.no_grad():
            for param in self.parameters():
                if random.random() < MUTATION_RATE:
                    noise = torch.randn_like(param) * MUTATION_STRENGTH
                    param.add_(noise)

# --- Game Entities ---
class Bird:
    IMG = None # Class variable to store the image

    def __init__(self, brain=None):
        self.y = SCREEN_HEIGHT / 2
        self.vel = 0
        self.rect = pygame.Rect(BIRD_X, int(self.y), BIRD_RADIUS * 2, BIRD_RADIUS * 2)
        
        self.alive = True
        self.fitness = 0
        self.score = 0
        self.last_inputs = np.zeros(INPUT_SIZE)
        self.last_output = 0
        
        if brain:
            self.brain = brain
        else:
            self.brain = Brain()
            # Initialize weights somewhat randomly but reasonably
            for p in self.brain.parameters():
                nn.init.normal_(p, 0, 1)

    def jump(self):
        self.vel = JUMP_STRENGTH

    def move(self):
        self.vel += GRAVITY
        self.y += self.vel
        self.rect.y = int(self.y)
        
        self.fitness += 1 # Frame survival contributes small amount to fitness

    def think(self, pipe):
        # Inputs: 
        # 1. Vertical distance to gap center
        # 2. Horizontal distance to pipe
        # 3. Vertical velocity
        
        if pipe:
            gap_center = pipe.rect_top.height + PIPE_GAP / 2
            dy = (gap_center - self.y) / SCREEN_HEIGHT
            dx = (pipe.rect_top.x - BIRD_X) / SCREEN_WIDTH
        else:
            dy = 0
            dx = 1
            
        vel_norm = self.vel / 10.0
        
        input_tensor = torch.tensor([[dy, dx, vel_norm]], dtype=torch.float32)
        
        with torch.no_grad():
            output = self.brain(input_tensor)
            
        # Store activations for visualization
        self.last_inputs = input_tensor.cpu().numpy()[0]
        self.last_output = output.item()
            
        if self.last_output > 0.5:
            self.jump()
            
    def check_collision(self, pipes):
        # Floor / Ceiling
        if self.rect.top < 0 or self.rect.bottom > SCREEN_HEIGHT:
            self.alive = False
            return True
            
        # Pipes
        for pipe in pipes:
            if self.rect.colliderect(pipe.rect_top) or self.rect.colliderect(pipe.rect_bottom):
                self.alive = False
                return True
        return False
        
    def draw(self, screen):
        if self.alive and self.IMG:
            # Rotate based on velocity
            # vel < 0 (up) -> angle > 0
            # vel > 0 (down) -> angle < 0
            angle = self.vel * -3
            
            # Clamp angle
            if angle > 25:
                angle = 25
            if angle < -90:
                angle = -90
                
            rotated_image = pygame.transform.rotate(self.IMG, angle)
            new_rect = rotated_image.get_rect(center=self.rect.center)
            screen.blit(rotated_image, new_rect.topleft)
        elif self.alive:
             # Fallback if image load failed
             pygame.draw.circle(screen, (255, 215, 0), self.rect.center, BIRD_RADIUS)

class Pipe:
    IMG = None

    def __init__(self, x):
        self.x = x
        self.width = 60
        self.gap_start = random.randint(100, SCREEN_HEIGHT - 100 - PIPE_GAP)
        
        self.rect_top = pygame.Rect(self.x, 0, self.width, self.gap_start)
        self.rect_bottom = pygame.Rect(self.x, self.gap_start + PIPE_GAP, self.width, SCREEN_HEIGHT - (self.gap_start + PIPE_GAP))
        
        self.passed = False

    def move(self):
        self.x -= PIPE_SPEED
        self.rect_top.x = self.x
        self.rect_bottom.x = self.x

    def draw(self, screen):
        if self.IMG:
             # Draw wrapper to tile the texture
             for rect in [self.rect_top, self.rect_bottom]:
                 # Create a surface for the pipe segment
                 pipe_surface = pygame.Surface((rect.width, rect.height))
                 
                 # Tile the image
                 for x in range(0, rect.width, self.IMG.get_width()):
                     for y in range(0, rect.height, self.IMG.get_height()):
                         pipe_surface.blit(self.IMG, (x, y))
                 
                 screen.blit(pipe_surface, rect.topleft)
                 
                 # Optional: Add border
                 pygame.draw.rect(screen, BLACK, rect, 2)
        else:
            pygame.draw.rect(screen, PIPE_COLOR, self.rect_top)
            pygame.draw.rect(screen, PIPE_COLOR, self.rect_bottom)

# --- Manager & Helpers ---

def draw_network(screen, bird, x_offset, y_offset):
    # Retrieve weights
    with torch.no_grad():
        w1 = bird.brain.l1.weight.cpu().numpy() # (6, 3)
        w2 = bird.brain.l2.weight.cpu().numpy() # (6, 6)
        w3 = bird.brain.l3.weight.cpu().numpy() # (1, 6)
        
        b1 = bird.brain.l1.bias.cpu().numpy()   # (6,)
        b2 = bird.brain.l2.bias.cpu().numpy()   # (6,)
        b3 = bird.brain.l3.bias.cpu().numpy()   # (1,)
        
    # Coordinates
    layer_nodes = [INPUT_SIZE, HIDDEN_SIZE, HIDDEN_SIZE, OUTPUT_SIZE]
    layer_x_spacing = 100 # Reduced spacing to fit 4 layers
    node_y_spacing = 40
    
    # Calculate positions
    positions = []
    for i, count in enumerate(layer_nodes):
        layer_pos = []
        start_y = y_offset - (count * node_y_spacing) / 2
        for j in range(count):
            x = x_offset + i * layer_x_spacing
            layer_pos.append((x, start_y + j * node_y_spacing))
        positions.append(layer_pos)
        
    # Draw Weights (Lines)
    def get_color(val):
        color = RED if val > 0 else GREEN
        width = int(min(abs(val) * 3, 5))
        return color, max(1, width)
    
    # Input -> Hidden 1
    for i in range(INPUT_SIZE):
        for j in range(HIDDEN_SIZE):
            weight = w1[j][i]
            color, width = get_color(weight)
            pygame.draw.line(screen, color, positions[0][i], positions[1][j], width)
            
    # Hidden 1 -> Hidden 2
    for i in range(HIDDEN_SIZE):
        for j in range(HIDDEN_SIZE):
            weight = w2[j][i]
            color, width = get_color(weight)
            pygame.draw.line(screen, color, positions[1][i], positions[2][j], width)

    # Hidden 2 -> Output
    for i in range(HIDDEN_SIZE):
        for j in range(OUTPUT_SIZE):
            weight = w3[j][i]
            color, width = get_color(weight)
            pygame.draw.line(screen, color, positions[2][i], positions[3][j], width)

    # Draw Biases
    # Hidden 1 Biases
    for i in range(HIDDEN_SIZE):
        val = b1[i]
        color, width = get_color(val)
        pos = positions[1][i]
        draw_pos_start = (pos[0], pos[1] - 20)
        pygame.draw.line(screen, color, draw_pos_start, pos, width)
        pygame.draw.circle(screen, color, draw_pos_start, 3)
        
    # Hidden 2 Biases
    for i in range(HIDDEN_SIZE):
        val = b2[i]
        color, width = get_color(val)
        pos = positions[2][i]
        draw_pos_start = (pos[0], pos[1] - 20)
        pygame.draw.line(screen, color, draw_pos_start, pos, width)
        pygame.draw.circle(screen, color, draw_pos_start, 3)

    # Output Layer Bias
    for i in range(OUTPUT_SIZE):
        val = b3[i]
        color, width = get_color(val)
        pos = positions[3][i]
        draw_pos_start = (pos[0], pos[1] - 20)
        pygame.draw.line(screen, color, draw_pos_start, pos, width)
        pygame.draw.circle(screen, color, draw_pos_start, 3)
            
    # Draw Nodes
    # Input Nodes
    for i, pos in enumerate(positions[0]):
        val = bird.last_inputs[i]
        intensity = min(max(val, 0), 1) * 255
        color = (intensity, intensity, intensity) 
        pygame.draw.circle(screen, color, (int(pos[0]), int(pos[1])), 8)
        pygame.draw.circle(screen, BLACK, (int(pos[0]), int(pos[1])), 8, 1)

    # Hidden 1 Nodes
    for i, pos in enumerate(positions[1]):
         val = bird.brain.hidden1_activations[i] if hasattr(bird.brain, 'hidden1_activations') else 0
         intensity = min(max(val, 0), 1) * 255
         color = (intensity, intensity, intensity)
         pygame.draw.circle(screen, color, (int(pos[0]), int(pos[1])), 8)
         pygame.draw.circle(screen, BLACK, (int(pos[0]), int(pos[1])), 8, 1)
         
    # Hidden 2 Nodes
    for i, pos in enumerate(positions[2]):
         val = bird.brain.hidden2_activations[i] if hasattr(bird.brain, 'hidden2_activations') else 0
         intensity = min(max(val, 0), 1) * 255
         color = (intensity, intensity, intensity)
         pygame.draw.circle(screen, color, (int(pos[0]), int(pos[1])), 8)
         pygame.draw.circle(screen, BLACK, (int(pos[0]), int(pos[1])), 8, 1)

    # Output Node
    for i, pos in enumerate(positions[3]):
        val = bird.last_output
        intensity = min(max(val, 0), 1) * 255
        color = (intensity, 0, 0) if val > 0.5 else (intensity, intensity, intensity)
        pygame.draw.circle(screen, color, (int(pos[0]), int(pos[1])), 8)
        pygame.draw.circle(screen, BLACK, (int(pos[0]), int(pos[1])), 8, 1)

def reset_game(population=None):
    if population is None:
        population = [Bird() for _ in range(POPULATION_SIZE)]
    
    pipes = [Pipe(SCREEN_WIDTH + 100)]
    return population, pipes

def evolve_population(dead_birds):
    # Sort by fitness (descending)
    dead_birds.sort(key=lambda b: b.fitness, reverse=True)
    
    # Selection: Top 10%
    cutoff = int(len(dead_birds) * 0.1)
    elites = dead_birds[:cutoff]
    
    new_pop = []
    
    # Elitism: Keep best unchanged
    if elites:
        best_bird = Bird(brain=elites[0].brain) # Copy brain
        new_pop.append(best_bird)
        
    # Reproduction + Mutation
    while len(new_pop) < POPULATION_SIZE:
        parent = random.choice(elites) if elites else dead_birds[0]
        child_brain = Brain()
        
        # Copy weights
        child_brain.load_state_dict(parent.brain.state_dict())
        
        # Mutate
        child_brain.mutate()
        
        new_pop.append(Bird(brain=child_brain))
        
    return new_pop

# --- Main Game Loop ---
def main():
    pygame.init()
    screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
    pygame.display.set_caption("BEATING FLAPPY BIRD")
    
    try:
        icon_img = pygame.image.load("assets/rudolph.png")
        pygame.display.set_icon(icon_img)
    except Exception as e:
        print(f"Error loading icon: {e}")

    clock = pygame.time.Clock()
    font = pygame.font.SysFont('Arial', 20)
    
    # Load Assets
    try:
        background_img = pygame.image.load("assets/background.png")
        background_img = pygame.transform.scale(background_img, (SCREEN_WIDTH, SCREEN_HEIGHT))
    except Exception as e:
        print(f"Error loading background: {e}")
        background_img = None

    try:
        points_board_img = pygame.image.load("assets/points_board.png")
        # Scale it to a reasonable size for the stats
        points_board_img = pygame.transform.scale(points_board_img, (180, 100))
    except Exception as e:
        print(f"Error loading points board: {e}")
        points_board_img = None
        
    try:
        santa_img = pygame.image.load("assets/santa.png")
        # Scale santa to be roughly the size of the original bird (Bird Radius 25 -> Diameter 50)
        # We'll make it slightly larger for better visual
        santa_img = pygame.transform.scale(santa_img, (80, 60))
        Bird.IMG = santa_img
    except Exception as e:
        print(f"Error loading santa: {e}")
        Bird.IMG = None
        
    try:
        brick_img = pygame.image.load("assets/brick.png")
        # Ensure brick is a reasonable size for tiling if needed, or keep original
        # Let's scale it slightly to match pipe width if it's too big/small
        brick_img = pygame.transform.scale(brick_img, (60, 60)) # Match pipe width
        Pipe.IMG = brick_img
    except Exception as e:
        print(f"Error loading brick: {e}")
        Pipe.IMG = None

    population, pipes = reset_game()
    dead_birds = []

    global_high_score = 0
    generation_count = 1
    last_pipe_time = pygame.time.get_ticks()
    
    running = True
    while running:
        clock.tick(FPS)
        
        # Event Handling
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
        
        # Game Logic
        # 1. Update Pipes
        current_time = pygame.time.get_ticks()
        if current_time - last_pipe_time > PIPE_FREQUENCY:
            pipes.append(Pipe(SCREEN_WIDTH))
            last_pipe_time = current_time
            
        for pipe in pipes:
            pipe.move()
            
        # Remove off-screen pipes
        if pipes and pipes[0].x < -100:
            pipes.pop(0)
            
        # Get target pipe (the next one)
        target_pipe = None
        for pipe in pipes:
            if pipe.x + pipe.width > BIRD_X:
                target_pipe = pipe
                break
        
        # 2. Update Birds
        any_alive = False
        best_current_bird = None
        max_fitness = -1
        
        for bird in population:
            if bird.alive:
                bird.think(target_pipe)
                bird.move()
                bird.check_collision(pipes)
                
                if bird.alive:
                    any_alive = True
                    # Update max fitness for current gen tracking
                    if bird.fitness > max_fitness:
                        max_fitness = bird.fitness
                        best_current_bird = bird

        # Score Counting (Pipes passed)
        for pipe in pipes:
            # If pipe moves past the bird (BIRD_X) and hasn't been counted yet
            if not pipe.passed and pipe.x + pipe.width < BIRD_X:
                pipe.passed = True
                for bird in population:
                    if bird.alive:
                        bird.score += 1
                        bird.fitness += 500 # Huge bonus for passing pipe
                    
        # Update Global High Score
        current_gen_max_score = 0
        for bird in population:
            if bird.score > current_gen_max_score:
                current_gen_max_score = bird.score
        
        if current_gen_max_score > global_high_score:
            global_high_score = current_gen_max_score
        
        # 3. Check Generation End
        if not any_alive:
            # Collect everyone
            dead_birds = population # All are dead/finished
            population = evolve_population(dead_birds)
            pipes = [Pipe(SCREEN_WIDTH + 100)]
            generation_count += 1
            last_pipe_time = pygame.time.get_ticks()
            dead_birds = [] # Reset for next run
            continue
            
        # --- Rendering ---
        
        # 0. Fill Screen White (to clear)
        screen.fill(WHITE)

        # 1. Background
        if background_img:
            screen.blit(background_img, (0, 0))
        else:
            # Fallback Gradient
            for y in range(SCREEN_HEIGHT):
                r = BG_COLOR_TOP[0] + (BG_COLOR_BOTTOM[0] - BG_COLOR_TOP[0]) * y / SCREEN_HEIGHT
                g = BG_COLOR_TOP[1] + (BG_COLOR_BOTTOM[1] - BG_COLOR_TOP[1]) * y / SCREEN_HEIGHT
                b = BG_COLOR_TOP[2] + (BG_COLOR_BOTTOM[2] - BG_COLOR_TOP[2]) * y / SCREEN_HEIGHT
                pygame.draw.line(screen, (r, g, b), (0, y), (SCREEN_WIDTH, y))
            
        # 2. Draw Pipes
        for pipe in pipes:
            pipe.draw(screen)
            
        # 3. Draw Birds
        alive_count = 0
        for bird in population:
            if bird.alive:
                bird.draw(screen)
                alive_count += 1
                
        # 4. Draw UI (Top Left)
        
        # Draw Points Board Background
        if points_board_img:
            screen.blit(points_board_img, (0, 0))
        
        # Draw Text (White for better contrast on dark board)
        gen_text = font.render(f"Generation: {generation_count}", True, WHITE)
        alive_text = font.render(f"Alive: {alive_count}", True, WHITE)
        score_text = font.render(f"High Score: {int(global_high_score)}", True, WHITE)
        
        screen.blit(gen_text, (25, 20))
        screen.blit(alive_text, (25, 45))
        screen.blit(score_text, (25, 70))
        
        # 5. NN Visualization
        if best_current_bird:
            # Move to Top Right
            draw_network(screen, best_current_bird, SCREEN_WIDTH - 350, 200)
        
        pygame.display.flip()

    pygame.quit()

if __name__ == "__main__":
    main()
