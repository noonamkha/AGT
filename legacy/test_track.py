import trackio
import random
import time
from func.random_seed import fix_seed
from datetime import datetime
from logab import log_wrap
epochs = 1


if __name__ == "__main__":
    with log_wrap():
        fix_seed()
        trackio.init(
            project="test-project",
            name=f"test-name {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            # config={"epochs": epochs, "learning_rate": 0.001, "batch_size": 64}
        )

        for epoch in range(epochs):
            for batch_idx in range(1000):
                train_loss = random.uniform(0.2, 1.0)
                if batch_idx % 5 == 0:
                    val_loss = train_loss - random.uniform(0.01, 0.1)
                    print(f"idx: {batch_idx} --------------val: {val_loss}")
                print(f"idx: {batch_idx} train: {train_loss}")

                trackio.log({
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                })

                time.sleep(2)

        trackio.finish()