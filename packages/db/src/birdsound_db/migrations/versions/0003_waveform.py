"""The outline of a recording for the player.

Revision ID: 0003
Revises: 0002
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # empty for recordings analysed before: their page shows the spectrogram alone
    op.add_column("recordings", sa.Column("waveform", postgresql.ARRAY(sa.SmallInteger())))


def downgrade() -> None:
    op.drop_column("recordings", "waveform")
