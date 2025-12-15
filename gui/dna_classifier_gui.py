"""
Interactive DNA Sequence Classifier GUI
Uses trained models to predict taxonomic groups from DNA sequences.

Features:
- Manual DNA sequence input
- Clipboard paste support (Ctrl+V)
- FASTA file upload
- Preset example sequences
- Random sequence generator
- Real-time predictions from all three models
- Arrow navigation to switch between model results
"""

import pygame
import sy   s
import os
import numpy as np
import pickle
from pathlib import Path
import pyperclip

# Add parent directory to path so we can import from src
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

# Set up display before importing tensorflow
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = "1"

# Initialize pygame
pygame.init()

# Constants
WIDTH, HEIGHT = 1200, 750
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (200, 200, 200)
LIGHT_GRAY = (240, 240, 240)
DARK_GRAY = (100, 100, 100)
BLUE = (52, 152, 219)
GREEN = (46, 204, 113)
RED = (231, 76, 60)
YELLOW = (241, 196, 15)
PURPLE = (155, 89, 182)
ORANGE = (230, 126, 34)

# DNA color scheme
DNA_COLORS = {
    'A': (0, 158, 115),    # Teal
    'C': (230, 159, 0),    # Orange
    'G': (86, 180, 233),   # Sky blue
    'T': (213, 94, 0),     # Vermillion
}

# Class colors for predictions
CLASS_COLORS = {
    'Mammal': (231, 76, 60),
    'Bird': (52, 152, 219),
    'Fish': (52, 152, 219),
    'Insect': (241, 196, 15),
    'Plant': (46, 204, 113),
    'Bacteria': (155, 89, 182)
}

# Fonts
FONT_LARGE = pygame.font.Font(None, 48)
FONT_MEDIUM = pygame.font.Font(None, 28)
FONT_SMALL = pygame.font.Font(None, 22)

# Preset sequences (examples from each class)
PRESET_SEQUENCES = {
    'Mammal Example': 'ATCCTTTGGAGCCAAAGACTCGAACAGACATGCGAGACCTCTACCAACTGAAGGTTTCGTGAGCGCACTCCTTTGCCAAGATCTTGGTGAATAGTCTTTC',
    'Bird Example': 'GCCCCCATAGCTTAACCCACAAAGCATGGCACTGAAGATGCCAAGATGGTACCTACTATACCTGTGGGCAAAAGACTTAGTCCTAACCTTTCTATTGGTT',
    'Fish Example': 'CATTTCGCGGTGACGCAGAGCCGTAATGGCGGCCGTGTGCAGAATGCTGCGACAGGTTTCTCGTGCGCGCGCCGCTGTCAGACTGCTGTGTTCGCGCGCA',
    'Insect Example': 'AAAATAAAGATATTGGAACTTTATATTTTATTTTTGGAGCTTGAGCTGGAATAGTTGGAACATCTTTAAGAATTTTAATTCGAGCTGAATTAGGACATCC',
    'Plant Example': 'TGGATAAATGGGGTGCTTTCCGATCTACGGTCCCTCGGAACAAAGGGTTAGGCAGGTAGTATGGGCCCTCTGACTTCCAGCTATGTGCTTGTGCGGCTCC',
    'Bacteria Example': 'ATGGCCGTTAAAGCCTCCGGGCGTTTTGTCCCTCCGTCAGCATTTACCGCAGGCACCGGTAAGACGTTTACCGGTGCTTATGCATGGAACGCGCCACGCG'
}


class DNAClassifierGUI:
    def __init__(self):
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("DNA Sequence Classifier")
        self.clock = pygame.time.Clock()
        
        # Input state
        self.dna_input = ""
        self.input_active = False
        self.cursor_visible = True
        self.cursor_timer = 0
        
        # UI elements
        self.setup_ui()
        
        # Models (lazy load)
        self.models_loaded = False
        self.nb_model = None
        self.nb_vectorizer = None
        self.cnn_model = None
        self.cnn_bilstm_model = None
        self.class_names = None
        
        # Predictions
        self.predictions = None
        self.loading = False
        self.error_message = ""
        self.current_model_index = 0  # Track which model result to show
        
    def setup_ui(self):
        """Set up UI element positions"""
        # Input box
        self.input_box = pygame.Rect(50, 110, WIDTH - 100, 115)
        
        # Action Buttons
        button_width = 150
        button_height = 48
        button_spacing = 15
        start_x = 50
        start_y = 250
        
        self.buttons = {
            'predict': pygame.Rect(start_x, start_y, button_width, button_height),
            'paste': pygame.Rect(start_x + button_width + button_spacing, start_y, button_width, button_height),
            'clear': pygame.Rect(start_x + 2*(button_width + button_spacing), start_y, button_width, button_height),
            'load_fasta': pygame.Rect(start_x + 3*(button_width + button_spacing), start_y, button_width, button_height),
            'random': pygame.Rect(start_x + 4*(button_width + button_spacing), start_y, button_width, button_height),
        }
        
        # Preset buttons - 2 rows of 3
        preset_y = 325
        preset_width = 245
        preset_height = 48
        preset_spacing = 20
        self.preset_buttons = {}
        for i, name in enumerate(PRESET_SEQUENCES.keys()):
            row = i // 3
            col = i % 3
            x = start_x + col * (preset_width + preset_spacing)
            y = preset_y + row * (preset_height + 20)
            self.preset_buttons[name] = pygame.Rect(x, y, preset_width, preset_height)
        
        # Results area
        self.results_area = pygame.Rect(50, 445, WIDTH - 100, 270)
        
        # Arrow buttons for model navigation
        arrow_size = 40
        arrow_y = self.results_area.y + (self.results_area.height // 2) - (arrow_size // 2)
        self.arrow_left = pygame.Rect(self.results_area.x + 10, arrow_y, arrow_size, arrow_size)
        self.arrow_right = pygame.Rect(self.results_area.right - arrow_size - 10, arrow_y, arrow_size, arrow_size)
    
    def load_models(self):
        """Load trained models"""
        if self.models_loaded:
            return True
        
        try:
            self.loading = True
            self.error_message = "Loading models..."
            
            # Check if models exist
            if not os.path.exists('models/naive_bayes_model.pkl'):
                self.error_message = "Models not found! Please train models first using train_all.py"
                self.loading = False
                return False
            
            # Load Naive Bayes
            with open('models/naive_bayes_model.pkl', 'rb') as f:
                self.nb_model = pickle.load(f)
            with open('models/naive_bayes_vectorizer.pkl', 'rb') as f:
                self.nb_vectorizer = pickle.load(f)
            
            # Load CNN models (requires tensorflow)
            try:
                from tensorflow import keras
                if os.path.exists('models/cnn_model.h5'):
                    self.cnn_model = keras.models.load_model('models/cnn_model.h5')
                if os.path.exists('models/cnn_bilstm_model.h5'):
                    self.cnn_bilstm_model = keras.models.load_model('models/cnn_bilstm_model.h5')
            except:
                self.error_message = "TensorFlow models not available"
            
            # Class names
            self.class_names = ['Bacteria', 'Bird', 'Fish', 'Insect', 'Mammal', 'Plant']
            
            self.models_loaded = True
            self.loading = False
            self.error_message = ""
            return True
            
        except Exception as e:
            self.error_message = f"Error loading models: {str(e)}"
            self.loading = False
            return False
    
    def validate_sequence(self, seq):
        """Validate DNA sequence"""
        seq = seq.upper().replace(' ', '').replace('\n', '')
        if not seq:
            return None, "Please enter a DNA sequence"
        if not all(c in 'ACGT' for c in seq):
            return None, "Invalid characters! Only A, C, G, T allowed"
        if len(seq) < 50:
            return None, "Sequence too short (minimum 50 bp)"
        return seq, None
    
    def predict_sequence(self, sequence):
        """Make predictions using all available models"""
        if not self.load_models():
            return None
        
        try:
            from src.preprocessing import extract_kmers, one_hot_encode
            
            results = {}
            
            # Naive Bayes prediction
            if self.nb_model and self.nb_vectorizer:
                k = 6  # Must match the k value used during training
                kmers = extract_kmers([sequence], k)
                X = self.nb_vectorizer.transform(kmers)
                pred_proba = self.nb_model.predict_proba(X)[0]
                results['Naive Bayes'] = {
                    'probabilities': pred_proba,
                    'prediction': self.class_names[np.argmax(pred_proba)],
                    'confidence': float(np.max(pred_proba))
                }
            
            # CNN prediction
            if self.cnn_model:
                X = one_hot_encode([sequence], max_length=1000)
                pred_proba = self.cnn_model.predict(X, verbose=0)[0]
                results['CNN'] = {
                    'probabilities': pred_proba,
                    'prediction': self.class_names[np.argmax(pred_proba)],
                    'confidence': float(np.max(pred_proba))
                }
            
            # CNN-BiLSTM prediction
            if self.cnn_bilstm_model:
                X = one_hot_encode([sequence], max_length=1000)
                pred_proba = self.cnn_bilstm_model.predict(X, verbose=0)[0]
                results['CNN-BiLSTM'] = {
                    'probabilities': pred_proba,
                    'prediction': self.class_names[np.argmax(pred_proba)],
                    'confidence': float(np.max(pred_proba))
                }
            
            return results
            
        except Exception as e:
            self.error_message = f"Prediction error: {str(e)}"
            return None
    
    def generate_random_sequence(self, length=200):
        """Generate random DNA sequence"""
        return ''.join(np.random.choice(['A', 'C', 'G', 'T'], length))
    
    def paste_from_clipboard(self):
        """Paste and clean sequence from clipboard"""
        try:
            clipboard_text = pyperclip.paste()
            if not clipboard_text:
                self.error_message = "Clipboard is empty"
                return None
            
            # Clean the text: remove FASTA headers, spaces, newlines
            lines = clipboard_text.strip().split('\n')
            sequence = ''.join([
                line.strip() for line in lines 
                if not line.startswith('>') and not line.startswith(';')
            ])
            
            # Remove non-DNA characters except ACGT
            sequence = ''.join([c.upper() for c in sequence if c.upper() in 'ACGT'])
            
            if not sequence:
                self.error_message = "No valid DNA sequence found in clipboard"
                return None
            
            return sequence
            
        except Exception as e:
            self.error_message = f"Paste error: {str(e)}"
            return None
    
    def load_fasta_file(self):
        """Load sequence from FASTA file"""
        try:
            import tkinter as tk
            from tkinter import filedialog
            
            root = tk.Tk()
            root.withdraw()
            
            filename = filedialog.askopenfilename(
                title="Select FASTA file",
                filetypes=[("FASTA files", "*.fasta *.fa *.fna"), ("All files", "*.*")]
            )
            
            if filename:
                with open(filename, 'r') as f:
                    lines = f.readlines()
                    sequence = ''.join([line.strip() for line in lines if not line.startswith('>')])
                    return sequence
            
            return None
            
        except Exception as e:
            self.error_message = f"Error loading file: {str(e)}"
            return None
    
    def draw_button(self, rect, text, color=BLUE, hover=False):
        """Draw a button with rounded corners and shadow"""
        # Shadow effect
        shadow_rect = rect.copy()
        shadow_rect.x += 4
        shadow_rect.y += 4
        pygame.draw.rect(self.screen, (100, 100, 100), shadow_rect, border_radius=12)
        
        # Button color with hover effect
        button_color = tuple(min(c + 40, 255) for c in color) if hover else color
        pygame.draw.rect(self.screen, button_color, rect, border_radius=12)
        
        # Border
        border_color = tuple(max(c - 30, 0) for c in button_color)
        pygame.draw.rect(self.screen, border_color, rect, 3, border_radius=12)
        
        # Text
        text_surface = FONT_SMALL.render(text, True, WHITE)
        text_rect = text_surface.get_rect(center=rect.center)
        self.screen.blit(text_surface, text_rect)
    
    def draw_input_box(self):
        """Draw DNA sequence input box"""
        # Shadow
        shadow_rect = self.input_box.copy()
        shadow_rect.x += 3
        shadow_rect.y += 3
        pygame.draw.rect(self.screen, (150, 150, 150), shadow_rect, border_radius=10)
        
        # Box background
        color = BLUE if self.input_active else DARK_GRAY
        pygame.draw.rect(self.screen, WHITE, self.input_box, border_radius=10)
        pygame.draw.rect(self.screen, color, self.input_box, 4, border_radius=10)
        
        # Display sequence with color coding
        display_text = self.dna_input[-120:] if len(self.dna_input) > 120 else self.dna_input
        x_offset = self.input_box.x + 15
        y_offset = self.input_box.y + 20
        
        for i, char in enumerate(display_text.upper()):
            char_color = DNA_COLORS.get(char, BLACK)
            char_surface = FONT_MEDIUM.render(char, True, char_color)
            
            if x_offset + char_surface.get_width() > self.input_box.right - 15:
                x_offset = self.input_box.x + 15
                y_offset += 40
                if y_offset > self.input_box.bottom - 50:
                    break
            
            self.screen.blit(char_surface, (x_offset, y_offset))
            x_offset += char_surface.get_width() + 2
        
        # Cursor
        if self.input_active and self.cursor_visible:
            cursor_x = x_offset
            cursor_y = y_offset
            pygame.draw.line(self.screen, BLACK, (cursor_x, cursor_y), (cursor_x, cursor_y + 28), 3)
        
        # Info text
        info_text = f"Length: {len(self.dna_input)} bp"
        info_surface = FONT_SMALL.render(info_text, True, DARK_GRAY)
        self.screen.blit(info_surface, (self.input_box.x, self.input_box.bottom + 8))
    
    def draw_predictions(self):
        """Draw prediction results with navigation"""
        if not self.predictions:
            return
        
        # Get list of available models
        available_models = list(self.predictions.keys())
        if not available_models:
            return
        
        # Ensure current index is valid
        if self.current_model_index >= len(available_models):
            self.current_model_index = 0
        
        selected_model = available_models[self.current_model_index]
        result = self.predictions[selected_model]
        
        y_offset = self.results_area.y + 15
        
        # Title with model indicator
        title_text = f"Predictions: {self.current_model_index + 1}/{len(available_models)}"
        title = FONT_MEDIUM.render(title_text, True, BLACK)
        self.screen.blit(title, (self.results_area.x + 70, y_offset))
        y_offset += 40
        
        # Model name
        model_text = FONT_SMALL.render(f"{selected_model}:", True, BLACK)
        self.screen.blit(model_text, (self.results_area.x + 70, y_offset))
        y_offset += 30
        
        # Predicted class
        pred_class = result['prediction']
        confidence = result['confidence']
        pred_color = CLASS_COLORS.get(pred_class, BLUE)
        
        pred_text = FONT_LARGE.render(
            f"{pred_class} ({confidence*100:.1f}%)", 
            True, 
            pred_color
        )
        self.screen.blit(pred_text, (self.results_area.x + 70, y_offset))
        y_offset += 55
        
        # Probability bars
        bar_width = 180
        bar_height = 14
        col_spacing = 230
        row_spacing = 35
        
        for i, class_name in enumerate(self.class_names):
            prob = result['probabilities'][i]
            col = i % 2
            row = i // 2
            
            bar_x = self.results_area.x + 70 + col * col_spacing
            actual_bar_y = y_offset + row * row_spacing
            
            # Label
            label_text = f"{class_name}: {prob*100:.0f}%"
            label = FONT_SMALL.render(label_text, True, BLACK)
            self.screen.blit(label, (bar_x, actual_bar_y))
            
            # Bar
            bar_y = actual_bar_y + 18
            pygame.draw.rect(self.screen, LIGHT_GRAY, 
                           (bar_x, bar_y, bar_width, bar_height), border_radius=7)
            
            filled_width = int(bar_width * prob)
            bar_color = CLASS_COLORS.get(class_name, BLUE)
            if filled_width > 0:
                pygame.draw.rect(self.screen, bar_color, 
                               (bar_x, bar_y, filled_width, bar_height), border_radius=7)
            
            pygame.draw.rect(self.screen, DARK_GRAY, 
                           (bar_x, bar_y, bar_width, bar_height), 1, border_radius=7)
        
        # Draw arrows if multiple models
        if len(available_models) > 1:
            mouse_pos = pygame.mouse.get_pos()
            
            # Left arrow
            left_hover = self.arrow_left.collidepoint(mouse_pos)
            arrow_color = BLUE if left_hover else DARK_GRAY
            pygame.draw.rect(self.screen, WHITE, self.arrow_left, border_radius=8)
            pygame.draw.rect(self.screen, arrow_color, self.arrow_left, 2, border_radius=8)
            arrow_text = FONT_MEDIUM.render("<", True, arrow_color)
            arrow_rect = arrow_text.get_rect(center=self.arrow_left.center)
            self.screen.blit(arrow_text, arrow_rect)
            
            # Right arrow
            right_hover = self.arrow_right.collidepoint(mouse_pos)
            arrow_color = BLUE if right_hover else DARK_GRAY
            pygame.draw.rect(self.screen, WHITE, self.arrow_right, border_radius=8)
            pygame.draw.rect(self.screen, arrow_color, self.arrow_right, 2, border_radius=8)
            arrow_text = FONT_MEDIUM.render(">", True, arrow_color)
            arrow_rect = arrow_text.get_rect(center=self.arrow_right.center)
            self.screen.blit(arrow_text, arrow_rect)

    def handle_events(self):
        """Handle pygame events"""
        mouse_pos = pygame.mouse.get_pos()
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            
            if event.type == pygame.MOUSEBUTTONDOWN:
                # Input box clicked
                if self.input_box.collidepoint(event.pos):
                    self.input_active = True
                else:
                    self.input_active = False
                
                # Arrow navigation
                if self.predictions and len(self.predictions) > 1:
                    if self.arrow_left.collidepoint(event.pos):
                        self.current_model_index = (self.current_model_index - 1) % len(self.predictions)
                    elif self.arrow_right.collidepoint(event.pos):
                        self.current_model_index = (self.current_model_index + 1) % len(self.predictions)
                
                # Button clicks
                if self.buttons['predict'].collidepoint(event.pos):
                    seq, error = self.validate_sequence(self.dna_input)
                    if seq:
                        self.predictions = self.predict_sequence(seq)
                        self.current_model_index = 0
                    else:
                        self.error_message = error
                
                elif self.buttons['paste'].collidepoint(event.pos):
                    seq = self.paste_from_clipboard()
                    if seq:
                        self.dna_input = seq
                        self.predictions = None
                        self.error_message = ""
                
                elif self.buttons['clear'].collidepoint(event.pos):
                    self.dna_input = ""
                    self.predictions = None
                    self.error_message = ""
                    self.current_model_index = 0
                
                elif self.buttons['random'].collidepoint(event.pos):
                    self.dna_input = self.generate_random_sequence(200)
                    self.predictions = None
                
                elif self.buttons['load_fasta'].collidepoint(event.pos):
                    seq = self.load_fasta_file()
                    if seq:
                        self.dna_input = seq
                        self.predictions = None
                
                # Preset buttons
                for name, rect in self.preset_buttons.items():
                    if rect.collidepoint(event.pos):
                        self.dna_input = PRESET_SEQUENCES[name]
                        self.predictions = None
            
            if event.type == pygame.KEYDOWN and self.input_active:
                # Handle Ctrl+V or Cmd+V paste
                if event.key == pygame.K_v and (pygame.key.get_mods() & pygame.KMOD_CTRL or pygame.key.get_mods() & pygame.KMOD_META):
                    seq = self.paste_from_clipboard()
                    if seq:
                        self.dna_input = seq
                        self.predictions = None
                        self.error_message = ""
                elif event.key == pygame.K_RETURN:
                    seq, error = self.validate_sequence(self.dna_input)
                    if seq:
                        self.predictions = self.predict_sequence(seq)
                        self.current_model_index = 0
                    else:
                        self.error_message = error
                elif event.key == pygame.K_BACKSPACE:
                    self.dna_input = self.dna_input[:-1]
                    self.predictions = None
                else:
                    char = event.unicode.upper()
                    if char in 'ACGT':
                        self.dna_input += char
                        self.predictions = None
        
        return True
    
    def run(self):
        """Main game loop"""
        running = True
        
        while running:
            self.clock.tick(30)
            running = self.handle_events()
            
            # Update cursor blink
            self.cursor_timer += 1
            if self.cursor_timer > 15:
                self.cursor_visible = not self.cursor_visible
                self.cursor_timer = 0
            
            # Draw
            self.screen.fill(LIGHT_GRAY)
            
            # Title
            title = FONT_LARGE.render("DNA Sequence Classifier", True, BLACK)
            self.screen.blit(title, (WIDTH // 2 - title.get_width() // 2, 40))
            
            # Subtitle
            subtitle = FONT_SMALL.render("Enter DNA sequence or paste (Ctrl+V)", True, DARK_GRAY)
            self.screen.blit(subtitle, (WIDTH // 2 - subtitle.get_width() // 2, 85))
            
            # Input box
            self.draw_input_box()
            
            # Action Buttons
            mouse_pos = pygame.mouse.get_pos()
            self.draw_button(self.buttons['predict'], "Predict", GREEN, 
                           self.buttons['predict'].collidepoint(mouse_pos))
            self.draw_button(self.buttons['paste'], "Paste", ORANGE, 
                           self.buttons['paste'].collidepoint(mouse_pos))
            self.draw_button(self.buttons['clear'], "Clear", RED, 
                           self.buttons['clear'].collidepoint(mouse_pos))
            self.draw_button(self.buttons['load_fasta'], "Load Fasta", BLUE, 
                           self.buttons['load_fasta'].collidepoint(mouse_pos))
            self.draw_button(self.buttons['random'], "Random", PURPLE, 
                           self.buttons['random'].collidepoint(mouse_pos))
            
            # Preset buttons
            preset_colors = {
                'Mammal Example': ORANGE,
                'Bird Example': ORANGE,
                'Fish Example': BLUE,
                'Insect Example': YELLOW,
                'Plant Example': GREEN,
                'Bacteria Example': PURPLE
            }
            
            for name, rect in self.preset_buttons.items():
                color = preset_colors.get(name, BLUE)
                display_name = name.replace(' Example', '')
                self.draw_button(rect, display_name, color, 
                               rect.collidepoint(mouse_pos))
            
            # Results area
            shadow_rect = self.results_area.copy()
            shadow_rect.x += 3
            shadow_rect.y += 3
            pygame.draw.rect(self.screen, (180, 180, 180), shadow_rect, border_radius=15)
            pygame.draw.rect(self.screen, WHITE, self.results_area, border_radius=15)
            pygame.draw.rect(self.screen, DARK_GRAY, self.results_area, 3, border_radius=15)
            
            # Draw predictions or messages
            if self.predictions:
                self.draw_predictions()
            elif self.error_message:
                error_surface = FONT_MEDIUM.render(self.error_message, True, RED)
                self.screen.blit(error_surface, 
                               (self.results_area.centerx - error_surface.get_width() // 2,
                                self.results_area.centery))
            else:
                hint = FONT_MEDIUM.render("Results will appear here", True, DARK_GRAY)
                self.screen.blit(hint, 
                               (self.results_area.centerx - hint.get_width() // 2,
                                self.results_area.centery))
            
            pygame.display.flip()
        
        pygame.quit()


if __name__ == '__main__':
    app = DNAClassifierGUI()
    app.run()
