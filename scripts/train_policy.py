"""Script to train GRPO policy model using BrowserGym/OpenEnv."""
import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from services.trainer import trainer


async def main():
    """Main training function."""
    # Simulated EHR URL (run test_ehr_environment.py first)
    # Can also use any EHR URL for training
    ehr_url = "http://127.0.0.1:8080"
    
    print("=" * 60)
    print("GRPO Policy Model Training")
    print("Using BrowserGym/OpenEnv for RL Environment")
    print("=" * 60)
    print(f"Training on EHR: {ehr_url}")
    print("Make sure EHR is accessible (simulated or real)")
    print("=" * 60)
    
    # Train policy
    result = await trainer.train_on_simulated_ehr(
        ehr_url=ehr_url,
        num_episodes=50,  # Adjust based on your needs
        epochs_per_batch=5
    )
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Total episodes: {result['total_episodes']}")
    print(f"Collected episodes: {result['collected_episodes']}")
    print(f"Final loss: {result['final_training'].get('final_loss', 0.0):.4f}")
    print(f"Model saved to: {trainer.model_save_path}")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())


