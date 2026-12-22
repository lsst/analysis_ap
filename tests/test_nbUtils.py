# This file is part of analysis_ap.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Tests of the notebook display utilities."""

import unittest

import numpy as np

import lsst.afw.geom as afwGeom
import lsst.afw.table as afwTable
import lsst.geom
import lsst.utils.tests
from lsst.analysis.ap import nb_utils

VERES = "ext_trailedSources_Veres"


class TrailSegmentsTestCase(lsst.utils.tests.TestCase):
    """Tests of the trail segments drawn by `display_images`."""

    def setUp(self):
        self.wcs = afwGeom.makeSkyWcs(lsst.geom.Point2D(100, 100),
                                      lsst.geom.SpherePoint(45.0, 30.0, lsst.geom.degrees),
                                      afwGeom.makeCdMatrix(0.2*lsst.geom.arcseconds))

    def makeCatalog(self, trails, plugin=VERES):
        """Make a catalog with one source per trail.

        Every slot position is at (10, 10), away from the trail centroids.

        Parameters
        ----------
        trails : `list` [`tuple`]
            Fitted x, y, length, and angle, the algorithm key, and the
            algorithm flag of each source.
        plugin : `str`, optional
            Prefix of the trail fields.

        Returns
        -------
        catalog : `lsst.afw.table.SourceCatalog`
            Catalog with the trail fields set.
        """
        schema = afwTable.SourceTable.makeMinimalSchema()
        for name in ("ra", "dec", "length", "angle"):
            schema.addField(f"{plugin}_{name}", type="D")
        schema.addField(f"{plugin}_algorithmKey", type="I")
        schema.addField(f"{plugin}_flag_algorithm", type="Flag")
        catalog = afwTable.SourceCatalog(schema)
        for x, y, length, angle, algorithm, flag in trails:
            record = catalog.addNew()
            record.setCoord(self.wcs.pixelToSky(10, 10))
            sky = self.wcs.pixelToSky(x, y)
            record[f"{plugin}_ra"] = sky.getRa().asDegrees()
            record[f"{plugin}_dec"] = sky.getDec().asDegrees()
            record[f"{plugin}_length"] = length
            record[f"{plugin}_angle"] = angle
            record[f"{plugin}_algorithmKey"] = algorithm
            record[f"{plugin}_flag_algorithm"] = flag
        return catalog

    def testAcceptedTrails(self):
        """Only accepted fits are drawn, centered on the fitted centroid."""
        catalog = self.makeCatalog([
            (50, 60, 20, 0.0, 3, False),
            (80, 90, 2, np.pi/2, 3, False),
            # A rejected fit that kept its values, and a source not fit.
            (20, 20, 30, 0.0, 3, True),
            (30, 30, 30, 0.0, 1, False),
        ])
        segments = nb_utils._trail_segments_from(catalog, self.wcs)
        self.assertFloatsAlmostEqual(segments["x1"], np.array([40.0, 80.0]), atol=1e-6)
        self.assertFloatsAlmostEqual(segments["y1"], np.array([60.0, 89.0]), atol=1e-6)
        self.assertFloatsAlmostEqual(segments["x2"], np.array([60.0, 80.0]), atol=1e-6)
        self.assertFloatsAlmostEqual(segments["y2"], np.array([60.0, 91.0]), atol=1e-6)

    def testLengthScale(self):
        catalog = self.makeCatalog([(50, 60, 20, 0.0, 3, False)])
        segments = nb_utils._trail_segments_from(catalog, self.wcs, length_scale=2.0)
        self.assertFloatsAlmostEqual(segments["x2"] - segments["x1"], np.array([40.0]), atol=1e-6)

    def testNoTrails(self):
        self.assertIsNone(nb_utils._trail_segments_from(None, self.wcs))
        self.assertIsNone(nb_utils._trail_segments_from(self.makeCatalog([]), self.wcs))
        rejected = self.makeCatalog([(50, 60, 20, 0.0, 3, True)])
        self.assertIsNone(nb_utils._trail_segments_from(rejected, self.wcs))

    def testNaiveOnly(self):
        """Naive measurements are never used."""
        catalog = self.makeCatalog([(50, 60, 20, 0.0, 1, False)], plugin="ext_trailedSources_Naive")
        self.assertIsNone(nb_utils._trail_segments_from(catalog, self.wcs))


class MemoryTester(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    lsst.utils.tests.init()
    unittest.main()
