"""The 15 species of the first model.

The list is a copy of ``ml/data/species.yaml``, on purpose: a migration must do the same
thing in a year, whatever happens to that file, and the Docker image does not contain it.
A unit test keeps the two equal; a new species is a new migration.

Revision ID: 0002
Revises: 0001
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = ("code", "latin_name", "name_uk", "name_en")
SPECIES = (
    ("parus_major", "Parus major", "Велика синиця", "Great Tit"),
    ("turdus_merula", "Turdus merula", "Чорний дрізд", "Common Blackbird"),
    ("erithacus_rubecula", "Erithacus rubecula", "Вільшанка", "European Robin"),
    ("fringilla_coelebs", "Fringilla coelebs", "Зяблик", "Common Chaffinch"),
    ("sturnus_vulgaris", "Sturnus vulgaris", "Шпак звичайний", "Common Starling"),
    ("passer_domesticus", "Passer domesticus", "Горобець хатній", "House Sparrow"),
    ("cuculus_canorus", "Cuculus canorus", "Зозуля звичайна", "Common Cuckoo"),
    ("luscinia_luscinia", "Luscinia luscinia", "Соловейко східний", "Thrush Nightingale"),
    ("corvus_cornix", "Corvus cornix", "Ворона сіра", "Hooded Crow"),
    ("pica_pica", "Pica pica", "Сорока", "Eurasian Magpie"),
    ("dendrocopos_major", "Dendrocopos major", "Дятел звичайний", "Great Spotted Woodpecker"),
    ("sylvia_atricapilla", "Sylvia atricapilla", "Кропив'янка чорноголова", "Eurasian Blackcap"),
    ("phylloscopus_collybita", "Phylloscopus collybita", "Вівчарик-ковалик", "Common Chiffchaff"),
    ("emberiza_citrinella", "Emberiza citrinella", "Вівсянка звичайна", "Yellowhammer"),
    ("hirundo_rustica", "Hirundo rustica", "Ластівка сільська", "Barn Swallow"),
)

# not the ORM model: that one follows the newest schema, a migration sees the schema of its time
_table = sa.table("species", *(sa.column(name, sa.Text()) for name in COLUMNS))


def upgrade() -> None:
    op.bulk_insert(_table, [dict(zip(COLUMNS, row, strict=True)) for row in SPECIES])


def downgrade() -> None:
    codes = [row[0] for row in SPECIES]
    op.execute(_table.delete().where(_table.c.code.in_(codes)))
